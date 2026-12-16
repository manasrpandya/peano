#!/usr/bin/env python3


import os
import random
import pickle
import logging
import itertools
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import torch
import hydra
import wandb
from omegaconf import DictConfig

from main import setup_wandb
from domain import make_domain
from utility import GRUUtilityFunction, LengthUtilityFunction, TwoStageUtilityFunction
from util import get_device
from episode import ProofSearchEpisode
from search import SearcherAgent, SearcherResults, run_search_on_batch, load_search_model
from policy import ContrastivePolicy, RandomPolicy
from tactics import induce_tactics, rewrite_episode_using_tactics
import json, time  # INSTRUMENTATION
import repro_instrument as RI  # INSTRUMENTATION


logger = logging.getLogger(__name__)


MAX_NODES_LIMIT = 50000


def spawn_searcher(rank, iteration, domain, tactics, max_nodes, max_depth,
                   epsilon, model_type, model_path, seeds, device, torch_seed=None):
    # REPRODUCIBILITY: torch's default generator is randomly seeded in every new
    # (spawned) process, so RandomPolicy (iteration 0) and any torch randomness in
    # searchers differed between runs. Seed it when the trainer has a seed.
    if torch_seed is not None:
        torch.manual_seed(torch_seed)
    out_path = (f'rollouts/it{iteration}/searcher{rank}.pt'
                if rank is not None
                else None)

    _t0 = time.time()  # INSTRUMENTATION
    m = load_search_model(model_type, model_path, device=device)

    if out_path is not None and os.path.exists(out_path):
        with open(out_path, 'rb') as f:
            return pickle.load(f)

    algorithm = ('policy-beam-search'
                 if model_type in ('contrastive-policy', 'random-policy')
                 else 'best-first-search')

    agent = SearcherAgent(make_domain(domain, tactics),
                          m, max_nodes, max_depth,
                          epsilon=epsilon,
                          algorithm=algorithm)

    episodes = agent.run_batch(seeds)

    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        with open(out_path, 'wb') as f:
            pickle.dump(episodes, f)

        # INSTRUMENTATION: per-searcher timing and resources.
        with open(out_path + '.timing.json', 'w') as f:
            json.dump({'iteration': iteration, 'rank': rank, 'device': str(device),
                       'seconds': time.time() - _t0,
                       'attempted': len(episodes.episodes),
                       'solved': episodes.successes(),
                       'seeds': list(seeds),
                       'maxrss_mb': RI.maxrss_mb(),
                       'cuda_peak_mb': (RI.cuda_peak_mb(torch.device(device))
                                        if str(device) != 'cpu' else None)}, f)

    return episodes


class TrainerAgent:
    def __init__(self, config):
        self.batch_size = config.batch_size
        self.iterations = config.iterations
        self.n_searchers = config.n_searchers
        self.max_nodes = config.max_nodes
        self.max_depth = config.max_depth
        self.model_type = config.model.type
        self.algorithm = config.algorithm
        self.train_domains = config.train_domains
        self.passing_grade = config.get('passing_grade', 0.0)
        self.search_budget_multiplier = config.get('search_budget_multiplier', 10)
        self.adjust_search_budget_threshold = config.get('adjust_search_budget_threshold', 0.0)
        self.eval_domains = config.eval_domains
        self.accumulate = config.accumulate
        self.epsilon = config.epsilon
        self.config = config
        self.searcher_futures = []

    def start(self):
        'Reloads the last checkpoint.'

        if 'run_dir' in self.config:
            os.chdir(self.config.run_dir)

        last_checkpoint = None
        tactics = []

        for i in itertools.count(0):
            path_i = os.path.join(os.getcwd(), f'{i}.pt')

            if os.path.exists(path_i):
                last_checkpoint = path_i
            else:
                iteration = i
                break

        episodes, episodes_iteration = [], -1

        for it in range(iteration, -1, -1):
            episodes_path_i = os.path.join(os.getcwd(), f'episodes-{it}.pkl')
            if os.path.exists(episodes_path_i):
                with open(episodes_path_i, 'rb') as f:
                    episodes = pickle.load(f)
                # FIX (resume): was `episodes_iteration = i`, which marked episodes
                # from iteration `it` as belonging to the resumed iteration and made the
                # trainer skip search+evaluation and retrain on stale episodes.
                episodes_iteration = it
                print('Loaded', len(episodes), 'episodes from iteration', it)
                break

        if not episodes:
            print('Starting with no training episodes.')

        for it in range(iteration, -1, -1):
            tactics_path_i = os.path.join(os.getcwd(), f'tactics-{it}.pkl')
            if os.path.exists(tactics_path_i):
                with open(tactics_path_i, 'rb') as f:
                    tactics = pickle.load(f)
                print('Loaded tactics from iteration', it)
                break

        if not tactics:
            print('Starting with no tactics.')

        device = get_device(self.config.get('gpus') and self.config.gpus[-1])

        if last_checkpoint is None:
            if self.config.model.type == 'utility':
                m = GRUUtilityFunction(self.config.model)
            elif self.config.model.type == 'contrastive-policy':
                m = ContrastivePolicy(self.config.model)
            elif self.config.model.type == 'random-policy':
                m = RandomPolicy()
        else:
            print('Loading', last_checkpoint)
            # COMPAT: PyTorch>=2.6 defaults to weights_only=True; checkpoints are full pickled modules.
            m = torch.load(last_checkpoint, map_location=device, weights_only=False)

        m = m.to(device)
        return m, iteration, last_checkpoint, episodes, tactics, episodes_iteration

    def get_train_domain(self, curriculum_steps: int):
        return self.train_domains[min(curriculum_steps,
                                      len(self.train_domains) - 1)]

    def _training_seeds(self, seeds, it: int, j: int):
        # REPRODUCIBILITY: the original draws `random.choices(seeds, k=batch_size)` from
        # the global RNG, which domain.generate_derivation() reseeds on every problem and
        # evaluation/training consume, so two runs (e.g. with/without tactic induction)
        # see different training problems after iteration 0. When `seed` is set we draw
        # from the same distribution (uniform, with replacement) using a dedicated RNG
        # keyed by (seed, iteration, searcher), so matched runs get identical problems
        # and the schedule survives checkpoint restoration.
        if self.config.get('seed') is None:
            return random.choices(seeds, k=self.batch_size)
        rng = random.Random(f'{self.config.seed}-{it}-{j}')
        return rng.choices(seeds, k=self.batch_size)

    def _get_searcher_device(self, searcher_index: int):
        if 'gpus' in self.config:
            # COMPAT: with a single GPU (e.g. gpus=[0], as in the README), the original
            # expression divides by zero. Share the only GPU between trainer and searchers.
            if len(self.config.gpus) == 1:
                return self.config.gpus[0]
            return self.config.gpus[:-1][searcher_index % (len(self.config.gpus) - 1)]
        return 'cpu'

    def learn(self, seeds, eval_seeds):
        # INSTRUMENTATION/REPRODUCIBILITY: optional global seed (not in the original
        # code, where the initial model and iteration-0 training seeds were unseeded).
        if self.config.get('seed') is not None:
            RI.seed_everything(self.config.seed)
        m, iteration, last_checkpoint, episodes, tactics, ep_it = self.start()
        max_nodes = self.max_nodes
        curriculum_steps = 0
        last_train_success_rate = 0

        for it in range(iteration, self.config.iterations):
            _ckpt_for_eval = last_checkpoint  # INSTRUMENTATION: model evaluated at this iteration
            with ProcessPoolExecutor() as executor:
                logger.info("### Iteration %d ###", it)
                _T = {'iteration': it, 't_start': time.time()}  # INSTRUMENTATION
                _eval = {}

                if ep_it >= it:
                    logger.info('Loaded dumped episodes for this iteration.')
                    logger.info('%d total, %d successful',
                                len(episodes),
                                sum(1 for e in episodes if e.success))
                else:
                    # Spawn N searchers.
                    logger.info('Spawning searchers on %s, max_nodes = %d...',
                                self.get_train_domain(curriculum_steps), max_nodes)
                    wandb.log({'max_nodes': max_nodes,
                               'curriculum_steps': curriculum_steps})
                    for j in range(self.n_searchers):
                        params = {
                            'iteration': it,
                            'rank': j,
                            'domain': self.get_train_domain(curriculum_steps),
                            'tactics': tactics,
                            'max_nodes': max_nodes,
                            'max_depth': self.max_depth,
                            'epsilon': self.epsilon,
                            'model_type': self.model_type,
                            'model_path': last_checkpoint,
                            'seeds': self._training_seeds(seeds, it, j),
                            'device': self._get_searcher_device(j),
                            'torch_seed': (None if self.config.get('seed') is None
                                           else self.config.seed * 1000003 + it * 1000 + j),
                        }
                        logging.info('Searcher parameters: %s', str(params))
                        self.searcher_futures.append(executor.submit(spawn_searcher,
                                                                     **params))
                    # Evaluate the current agent.
                    _T['t_eval_start'] = time.time()
                    logger.info('Evaluating...')
                    success_rate = {}

                    for d in self.eval_domains:
                        if not os.path.exists(f'eval-episodes-{d}-{it}.pkl'):
                            eval_results = run_search_on_batch(
                                make_domain(d, tactics),
                                eval_seeds,
                                m,
                                self.algorithm,
                                self.max_nodes,
                                self.max_depth,
                                output_path=f'eval-episodes-{d}-{it}.pkl',
                                debug=False,
                                epsilon=0,
                            )

                            wandb.log({f'success_rate_{d}': eval_results.success_rate()})
                            success_rate[d] = eval_results.success_rate()
                            _eval[d] = {'solved': eval_results.successes(),
                                        'attempted': len(eval_results.episodes)}
                    _T['t_eval_end'] = time.time()

                    existing_episodes = len(episodes)

                    # Aggregate episodes from searchers.
                    for i, f in enumerate(self.searcher_futures):
                        logger.info('Waiting for searcher #%d...', i)
                        try:
                            result_i = f.result()
                        except BrokenProcessPool as e:
                            logger.warning('Searcher #%d failed: %s. Ignoring results...',
                                           i, str(e))
                            continue

                        for j in range(len(result_i.episodes)):
                            d = make_domain(result_i.episodes[j].domain, tactics)
                            result_i.episodes[j] = rewrite_episode_using_tactics(
                                result_i.episodes[j], d, tactics)

                        episodes.extend(result_i.episodes)

                    _T['t_search_end'] = time.time()  # includes rewriting with existing tactics
                    _T['new_episodes'] = len(episodes) - existing_episodes
                    _T['new_successes'] = sum(e.success for e in episodes[existing_episodes:])

                    # Index of the first episode to use for training.
                    start_index = (0 if self.accumulate else existing_episodes)

                    # Induce tactics from new episodes.
                    if self.config.get('induce_tactics'):
                        for _ in range(self.config.n_tactics):
                            _ti = time.time()
                            if self.config.get('induction_impl', 'upstream') == 'exact_dedup':
                                # RESEARCH (opt-in): exact, order-preserving fast induction;
                                # identical output to induce_tactics (see tactic_induction_fast.py).
                                from tactic_induction_fast import induce_tactics_grouped
                                proposals = induce_tactics_grouped(episodes[start_index:],
                                                                   self.config.n_tactics,
                                                                   self.config.min_tactic_score,
                                                                   tactics,
                                                                   self.config.get('induce_loops'),
                                                                   dedup_slices=True)
                            else:
                                proposals = induce_tactics(episodes[start_index:],
                                                           self.config.n_tactics,
                                                           self.config.min_tactic_score,
                                                           tactics,
                                                           self.config.get('induce_loops'))
                            _T.setdefault('induce_calls_seconds', []).append(time.time() - _ti)
                            if proposals:
                                # Take the top proposal, incorporate it and repeat.
                                new_tactic = (proposals[0]
                                              .rename(f'tactic{len(tactics):03d}'))

                                logging.info('Incorporating new tactic:\n%s\n', new_tactic)
                                tactics.append(new_tactic)

                                for i, e in enumerate(episodes):
                                    d = make_domain(e.domain, tactics)
                                    episodes[i] = new_tactic.rewrite_episode(e, d)
                            else:
                                break

                        _T['t_induce_end'] = time.time()
                        logging.info('Recomputing negatives after tactic induction...')
                        for e in episodes:
                            if e.success:
                                d = make_domain(e.domain, tactics)
                                e.recompute_negatives(d)
                        logging.info('Done.')
                        _T['t_negatives_end'] = time.time()

                    self.searcher_futures = []

                    with open(f'episodes-{it}.pkl', 'wb') as f:
                        pickle.dump(episodes[start_index:], f)

                    with open(f'tactics-{it}.pkl', 'wb') as f:
                        pickle.dump(tactics, f)

                    train_success_rate = (sum(e.success 
                                              for e in episodes[existing_episodes:]) / 
                                          (max(1, len(episodes) - existing_episodes)))

                    wandb.log({'train_success_rate': train_success_rate})

                    if train_success_rate >= self.passing_grade:
                        curriculum_steps += 1
                        logging.info('Success rate above passing grade, '
                                     'advancing in curriculum.')

                    if train_success_rate < 1 and \
                            (train_success_rate - last_train_success_rate) < \
                                self.adjust_search_budget_threshold:
                        max_nodes *= self.search_budget_multiplier
                        max_nodes = min(max_nodes, MAX_NODES_LIMIT)
                        logging.info('Train success rate too low (%f), '
                                     'increasing max search nodes to %d',
                                     train_success_rate, max_nodes)
                    else:
                        max_nodes = self.max_nodes

                    last_train_success_rate = train_success_rate

                # Fit model and update checkpoint.
                logger.info('Training model on %d episodes (%d successful)',
                            len(episodes) - start_index,
                            sum(1 for e in episodes[start_index:] if e.success))
                _T['t_fit_start'] = time.time()
                RI.pop_losses()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                m.fit(episodes[start_index:])
                _T['t_fit_end'] = time.time()
                last_checkpoint = os.path.join(os.getcwd(), f'{it}.pt')

                torch.save(m, last_checkpoint)
                logger.info('Wrote %s', last_checkpoint)

                # INSTRUMENTATION: one metrics record per iteration.
                _losses = RI.pop_losses()
                with open(f'losses-{it}.json', 'w') as f:
                    json.dump(_losses, f)
                _T.update({
                    't_end': time.time(),
                    'eval': _eval,
                    'eval_model_checkpoint': (os.path.basename(_ckpt_for_eval)
                                              if _ckpt_for_eval else 'random-init'),
                    'n_tactics': len(tactics),
                    'tactics': [t.name for t in tactics],
                    'train_episodes': len(episodes) - start_index,
                    'train_successful': sum(1 for e in episodes[start_index:] if e.success),
                    'gradient_steps': len(_losses),
                    'loss_mean': (sum(_losses) / len(_losses)) if _losses else None,
                    'loss_first100': (sum(_losses[:100]) / len(_losses[:100])) if _losses else None,
                    'loss_last100': (sum(_losses[-100:]) / len(_losses[-100:])) if _losses else None,
                    'loss_finite': all(map(lambda x: x == x and abs(x) != float('inf'), _losses)),
                    'trainer_maxrss_mb': RI.maxrss_mb(),
                    'trainer_cuda_peak_fit_mb': RI.cuda_peak_mb(),
                })
                RI.record(_T)


@hydra.main(version_base="1.2", config_path="config", config_name="trainer")
def main(cfg: DictConfig):
    torch.multiprocessing.set_start_method('spawn')

    if cfg.task == 'train':
        setup_wandb(cfg)
        RI.install_wandb_tap()  # INSTRUMENTATION

        seeds = range(*cfg.train_interval)
        eval_seeds = range(*cfg.eval_interval)

        trainer = TrainerAgent(cfg.trainer)
        trainer.learn(seeds, eval_seeds)

    elif cfg.task == 'test':
        tactics = []

        if cfg.get('tactics'):
            with open(cfg.tactics, 'rb') as f:
                tactics = pickle.load(f)

        episodes = spawn_searcher(None, None,
                                  cfg.domain,
                                  tactics,
                                  cfg.searcher.max_nodes,
                                  cfg.searcher.max_depth,
                                  cfg.searcher.epsilon,
                                  cfg.searcher.model_type,
                                  cfg.searcher.model_path,
                                  range(*cfg.searcher.seed_interval),
                                  torch.device(cfg.searcher.device))

        with open(cfg.output, 'wb') as f:
            pickle.dump(episodes, f)


if __name__ == '__main__':
    main()
