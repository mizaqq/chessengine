import torch
import random
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, Any
from src.envs.open_spiel_vector_env import OpenSpielVectorEnv
from src.envs.open_spiel_async_vector_env import OpenSpielAsyncVectorEnv
from src.model.chess_model import ChessPolicyProbs
from src.model.training import run_chess_training, A2C_PRESET, PPO_PRESET
from src.envs.start_positions import FenSampler, MixedSampler, StartPositionSampler, load_fens, load_puzzles, FinishCurriculum, load_finishes
from src.eval.finishes import evaluate_finishes
from src.eval.matches import play_match, summarize_match
from src.eval.technique import evaluate_technique
from src.envs.technique import DEFAULT_CAPS, TechniqueSampler
from src.envs.finish_mix import MixedFinishSampler
from src.training.opponent_pool import OpponentPool, PoolBoards, freeze
from src.eval.puzzles import evaluate_mate_in_one


SHAPING_MODES = ("potential", "none")
ALGORITHMS = {"a2c": A2C_PRESET, "ppo": PPO_PRESET}
ALGORITHM_KEYS = {  # config key -> preset key
    "ppo_epochs": "epochs", "ppo_minibatches": "minibatches", "clip_epsilon": "clip_epsilon",
    "normalize_advantage": "normalize_advantage", "value_coef": "value_coef", "gae_lambda": "gae_lambda",
}


def resolve_algorithm(config: Dict[str, Any]) -> Dict[str, Any]:
    """Update-step settings: `algorithm: a2c | ppo` picks a preset (design D3);
    explicit keys override it. a2c = 1 epoch, 1 minibatch, no clip, lambda 1
    (today's REINFORCE-with-baseline step); ppo = Schulman et al. 2017 values."""
    name = config.get("algorithm", "a2c")
    if name not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {name!r}; accepted values: {', '.join(ALGORITHMS)}")
    algo = dict(ALGORITHMS[name])
    for key, target in ALGORITHM_KEYS.items():
        if key in config and config[key] is not None:
            algo[target] = config[key]
    lam = float(algo["gae_lambda"])
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"gae_lambda must be in [0, 1], got {lam}")
    algo["gae_lambda"] = lam
    if algo["clip_epsilon"] is not None:
        algo["clip_epsilon"] = float(algo["clip_epsilon"])
        if algo["clip_epsilon"] <= 0:
            raise ValueError(f"clip_epsilon must be > 0 (or null for no clipping), got {algo['clip_epsilon']}")
    for key in ("epochs", "minibatches"):
        algo[key] = int(algo[key])
        if algo[key] < 1:
            raise ValueError(f"ppo_{key} must be >= 1, got {algo[key]}")
    algo["value_coef"] = float(algo["value_coef"])
    if algo["value_coef"] < 0:
        raise ValueError(f"value_coef must be >= 0, got {algo['value_coef']}")
    algo["normalize_advantage"] = bool(algo["normalize_advantage"])
    return algo


def resolve_shaping(config: Dict[str, Any]) -> float:
    """Resolve `shaping` and `shaping_scale` into the scale used by the returns walk.

    `potential` (default) applies potential-based material shaping with
    `shaping_scale` (default 0.2, must be >= 0). `none` disables shaping, which is
    outcome-only reward, and resolves to a scale of 0.
    """
    mode = config.get("shaping", "potential")
    if mode not in SHAPING_MODES:
        raise ValueError(
            f"Unknown shaping {mode!r}; accepted values: {', '.join(SHAPING_MODES)}"
        )
    scale = float(config.get("shaping_scale", 0.2))
    if scale < 0:
        raise ValueError(f"shaping_scale must be >= 0, got {scale}")
    return 0.0 if mode == "none" else scale


def resolve_puzzle_boards(config: Dict[str, Any]):
    """Return (sampler, num_puzzle_envs).

    Board count: `puzzle_boards` if given (integer in [0, num_envs]), else
    `round(puzzle_fraction * num_envs)` with `puzzle_fraction` in [0, 1], default 0.
    Sources: `puzzle_train_files: [{file, weight}, ...]` (weighted mix) or a single
    `puzzle_train_file`. 0 boards keeps today's behaviour; num_envs boards means
    no board ever sees an opening.
    """
    num_envs = int(config.get("num_envs", 12))
    fraction = float(config.get("puzzle_fraction", 0.0))
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"puzzle_fraction must be in [0, 1], got {fraction}")
    if "puzzle_boards" in config and config["puzzle_boards"] is not None:
        num_puzzle_envs = int(config["puzzle_boards"])
        if not 0 <= num_puzzle_envs <= num_envs:
            raise ValueError(f"puzzle_boards must be in [0, {num_envs}], got {num_puzzle_envs}")
    else:
        num_puzzle_envs = int(round(fraction * num_envs))
    if num_puzzle_envs == 0:
        return None, 0
    seed = int(config.get("seed", 42))
    files = config.get("puzzle_train_files")
    if files:
        sources = [(load_puzzles(entry["file"]), float(entry.get("weight", 1.0))) for entry in files]
        return MixedSampler(sources, seed=seed), num_puzzle_envs
    path = config.get("puzzle_train_file")
    if not path:
        raise ValueError("puzzle boards > 0 require puzzle_train_file or puzzle_train_files")
    return StartPositionSampler(load_puzzles(path), seed=seed), num_puzzle_envs


def resolve_eval_fn(config: Dict[str, Any]):
    """Held-out evaluation callable, or None.

    `puzzle_eval_files: {name: path}` reports each set under `<name>_top1`,
    `<name>_mate_prob`, `<name>_count`; a single `puzzle_eval_file` keeps the
    unprefixed `puzzle_*` keys.
    """
    named = config.get("puzzle_eval_files")
    finish_path = config.get("finish_eval_file")
    prior_match = resolve_prior_match(config)
    human_eval = resolve_human_eval(config)
    tech_games = int(config.get("technique_eval_games", 0) or 0)
    tech = resolve_technique_sets(config) if tech_games > 0 else None
    if named or finish_path or prior_match is not None or tech is not None or human_eval is not None:
        sets = {name: load_puzzles(path) for name, path in (named or {}).items()}
        finish_records = load_finishes(finish_path) if finish_path else None
        finish_kwargs = dict(
            depths=tuple(int(d) for d in config.get("finish_eval_depths", (2, 10, 20))),
            games=int(config.get("finish_eval_games", 100)),
            cap_margin=int(config.get("finish_cap_margin", 20)),
        )

        def eval_many(white, black, oriented=False):
            out = {}
            for name, puzzles in sets.items():
                r = evaluate_mate_in_one(white, black, puzzles, oriented=oriented)
                out.update({f"{name}_top1": r["puzzle_top1"], f"{name}_mate_prob": r["puzzle_mate_prob"],
                            f"{name}_count": r["puzzle_count"]})
            if finish_records is not None:
                out.update(evaluate_finishes(white, black, finish_records, oriented=oriented, **finish_kwargs))
            if prior_match is not None:
                out.update(prior_match(white, oriented))
            if human_eval is not None:
                out.update(human_eval(white))
            if tech is not None:
                out.update(evaluate_technique(white, black, tech[0], tech[1], games=tech_games,
                                              oriented=oriented, seed=int(config.get("seed", 42)) + 5000))
            return out
        return eval_many
    path = config.get("puzzle_eval_file")
    if not path:
        return None
    puzzles = load_puzzles(path)
    return lambda white, black, oriented=False: evaluate_mate_in_one(white, black, puzzles, oriented=oriented)


def resolve_prior_match(config: Dict[str, Any]):
    """`prior_score` evaluation: `prior_eval_games` games per colour (0 = off)
    between the learner and the checkpoint in `opponent_prior`, both sampling
    (`src/eval/matches.py`). Returns None when off."""
    games = int(config.get("prior_eval_games", 0) or 0)
    path = config.get("opponent_prior")
    if games <= 0 or not path:
        return None
    prior, _, oriented, _ = load_models(path)
    if not oriented:
        raise ValueError("opponent_prior must be a shared-network checkpoint")
    prior = freeze(prior)
    seed = int(config.get("seed", 42)) + 3000

    def match(model, oriented=True):
        if not oriented:
            raise ValueError("prior_score needs the shared network")
        was_training = model.training
        model.eval()
        counts = play_match(model, prior, games, seed=seed)
        if was_training:
            model.train()
        s = summarize_match(counts)
        return {"prior_score": s["score"], "prior_wins": s["wins"], "prior_losses": s["losses"], "prior_games": s["games"]}
    return match


def resolve_sil(config: Dict[str, Any]):
    """Self-imitation (Oh et al. 2018): `sil_updates` minibatches (0 = off) of `sil_batch`
    plies per update, drawn from a `sil_buffer`-ply replay of finished episodes with
    priority (R - V)+; loss weight `sil_loss_weight`, value weight `sil_value_weight`."""
    updates = int(config.get("sil_updates", 0) or 0)
    if updates == 0:
        return None
    out = {"updates": updates, "batch": int(config.get("sil_batch", 256)),
           "loss_weight": float(config.get("sil_loss_weight", 0.1)),
           "value_weight": float(config.get("sil_value_weight", 0.01)),
           "buffer": int(config.get("sil_buffer", 50000)), "seed": int(config.get("seed", 42)) + 6000}
    if updates < 0 or out["batch"] < 1 or out["buffer"] < out["batch"] or out["loss_weight"] < 0 or out["value_weight"] < 0:
        raise ValueError("sil_updates >= 0, sil_batch >= 1, sil_buffer >= sil_batch, weights >= 0")
    if not bool(config.get("shared_network", True)):
        raise ValueError("self-imitation requires shared_network")
    return out


def resolve_opponent_pool(config: Dict[str, Any], num_curriculum_envs: int):
    """Frozen-opponent pool (Bansal et al. 2017): the first `opponent_pool_boards`
    game boards after the puzzle and finishing boards play the learner against the
    prior in `opponent_prior` or one of its last `opponent_pool_size` snapshots
    taken every `opponent_snapshot_every` updates. Returns a `PoolBoards` or None
    (`opponent_pool_boards` 0 = today's self-play)."""
    n = int(config.get("opponent_pool_boards", 0) or 0)
    if n == 0:
        return None
    num_envs = int(config.get("num_envs", 12))
    if n < 0 or num_curriculum_envs + n > num_envs:
        raise ValueError(f"opponent_pool_boards must be in [0, {num_envs - num_curriculum_envs}], got {n}")
    if not bool(config.get("shared_network", True)):
        raise ValueError("opponent_pool_boards > 0 requires shared_network")
    size = int(config.get("opponent_pool_size", 4))
    every = int(config.get("opponent_snapshot_every", 50))
    if size < 0 or every <= 0:
        raise ValueError("opponent_pool_size must be >= 0 and opponent_snapshot_every > 0")
    path = config.get("opponent_prior")
    if not path:
        raise ValueError("opponent_pool_boards > 0 requires opponent_prior (the pool is empty before the first snapshot)")
    prior, _, oriented, _ = load_models(path)
    if not oriented:
        raise ValueError("opponent_prior must be a shared-network checkpoint")
    seed = int(config.get("seed", 42))
    # Sampling rule (change prior-anchored-selfplay): uniform (default) or pfsp with
    # weight (1 - win_rate)^pfsp_power + pfsp_min_weight per member.
    pool = OpponentPool(prior, size=size, snapshot_every=every, seed=seed + 4000,
                        sampling=str(config.get("opponent_pool_sampling", "uniform")),
                        power=float(config.get("pfsp_power", 2.0)), min_weight=float(config.get("pfsp_min_weight", 0.05)),
                        exploiter_size=int(config.get("exploiter_pool_size", 4)))
    return PoolBoards(range(num_curriculum_envs, num_curriculum_envs + n), pool, seed=seed + 4001)


def resolve_ppg(config: Dict[str, Any]):
    """Single-network PPG (change value-learning, Cobbe et al. 2021); None when `ppg` is false."""
    if not bool(config.get("ppg", False)):
        return None
    if not bool(config.get("shared_network", True)):
        raise ValueError("ppg requires shared_network")
    out = {"interval": int(config.get("ppg_interval", 32)), "aux_epochs": int(config.get("ppg_aux_epochs", 6)),
           "aux_minibatches": int(config.get("ppg_aux_minibatches", 16)),
           "beta_clone": float(config.get("ppg_beta_clone", 1.0))}
    if out["interval"] <= 0 or out["aux_epochs"] < 0 or out["aux_minibatches"] <= 0 or out["beta_clone"] < 0:
        raise ValueError("ppg_interval and ppg_aux_minibatches must be > 0, ppg_aux_epochs and ppg_beta_clone >= 0")
    return out


def resolve_replay(config: Dict[str, Any]):
    """Replay of the last K rollouts with V-trace (change vtrace-replay, Espeholt et al. 2018); None when
    `replay_rollouts` is 1 (today's on-policy PPO)."""
    k = config.get("replay_rollouts", 1); k = 1 if k is None else int(k)
    rho_bar, c_bar = float(config.get("vtrace_rho_bar", 1.0)), float(config.get("vtrace_c_bar", 1.0))
    if k < 1:
        raise ValueError(f"replay_rollouts must be >= 1, got {k}")
    if rho_bar <= 0 or c_bar <= 0 or c_bar > rho_bar:
        raise ValueError("vtrace_rho_bar and vtrace_c_bar must be > 0 with c_bar <= rho_bar (IMPALA: rho_bar >= c_bar)")
    if k == 1:
        return None
    if not bool(config.get("shared_network", True)):
        raise ValueError("replay_rollouts > 1 requires shared_network")
    return {"rollouts": k, "rho_bar": rho_bar, "c_bar": c_bar}


def resolve_rnd(config: Dict[str, Any]):
    """Random Network Distillation novelty bonus (change rnd-exploration, Burda et al. 2018); None when
    `rnd_coef` is 0."""
    coef = float(config.get("rnd_coef", 0.0) or 0.0)
    frac, lr = float(config.get("rnd_predictor_fraction", 0.25)), float(config.get("rnd_lr", 1e-4))
    if coef < 0 or not 0 < frac <= 1 or lr <= 0:
        raise ValueError("rnd_coef must be >= 0, rnd_predictor_fraction in (0, 1], rnd_lr > 0")
    if coef == 0:
        return None
    return {"coef": coef, "fraction": frac, "lr": lr}


def resolve_mmd(config: Dict[str, Any]):
    """Moving-magnet regulariser (change mmd-magnet, Sokota et al. 2023); None when `mmd_alpha` is 0."""
    alpha = float(config.get("mmd_alpha", 0.0) or 0.0)
    rate = float(config.get("mmd_magnet_rate", 0.02))
    if alpha < 0 or not 0 < rate <= 1:
        raise ValueError("mmd_alpha must be >= 0 and mmd_magnet_rate in (0, 1]")
    if alpha == 0:
        return None
    if not bool(config.get("shared_network", True)):
        raise ValueError("mmd_alpha > 0 requires shared_network")
    return {"alpha": alpha, "rate": rate}


def resolve_reply_aux(config: Dict[str, Any]) -> float:
    """Opponent-reply auxiliary loss weight (change opponent-reply-aux, KataGo Wu 2019 §3.4); 0 = off, no head."""
    coef = float(config.get("reply_aux_coef", 0.0) or 0.0)
    if coef < 0:
        raise ValueError(f"reply_aux_coef must be >= 0, got {coef}")
    if coef > 0 and not bool(config.get("shared_network", True)):
        raise ValueError("reply_aux_coef > 0 requires shared_network")
    if coef > 0 and int(config.get("replay_rollouts", 1) or 1) > 1:
        raise ValueError("reply_aux_coef > 0 does not support replay_rollouts > 1 (replayed batches carry no reply targets)")
    return coef


def value_head_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Value head settings (change value-learning): 1 bin = scalar MSE head; > 1 = HL-Gauss."""
    bins = int(config.get("value_bins", 1) or 1)
    if bins < 1:
        raise ValueError("value_bins must be >= 1")
    if bins == 1:
        return {}
    vmin, vmax = float(config.get("value_min", -2.2)), float(config.get("value_max", 2.2))
    if vmax <= vmin:
        raise ValueError("value_max must exceed value_min")
    return {"value_bins": bins, "value_min": vmin, "value_max": vmax,
            "value_sigma_ratio": float(config.get("value_sigma_ratio", 0.75))}


def resolve_exploiter(config: Dict[str, Any], num_curriculum_envs: int):
    """Learned exploiter (change learned-exploiter): the `exploiter_boards` game boards after the
    pool (and sparring) boards play the learner against a live exploiter trained to beat it.
    Returns the settings dict (the boards are built once the learner exists) or None when off."""
    n = int(config.get("exploiter_boards", 0) or 0)
    if n == 0:
        return None
    num_envs = int(config.get("num_envs", 12))
    first = (num_curriculum_envs + int(config.get("opponent_pool_boards", 0) or 0)
             + int(config.get("sparring_boards", 0) or 0))
    if int(config.get("sparring_boards", 0) or 0) > 0:
        raise ValueError("exploiter_boards and sparring_boards cannot both be on")
    if n < 0 or first + n > num_envs:
        raise ValueError(f"exploiter_boards {n} after {first} puzzle/finishing/pool boards exceeds num_envs {num_envs}")
    if not bool(config.get("shared_network", True)):
        raise ValueError("exploiter_boards > 0 requires shared_network")
    return {"board_ids": list(range(first, first + n)),
            "window": int(config.get("exploiter_window", 100)),
            "reset_score": float(config.get("exploiter_reset_score", 0.7)),
            "timeout": int(config.get("exploiter_timeout", 300)),
            "seed": int(config.get("seed", 42)) + 4200}


def resolve_sparring(config: Dict[str, Any], num_curriculum_envs: int):
    """Sparring boards (change sparring-boards): the `sparring_boards` game boards right
    after the pool boards play the learner against a strength-limited engine at
    `sparring_elo` with `sparring_movetime` seconds per move. Returns a `SparringBoards`
    or None (`sparring_boards` 0 = off)."""
    n = int(config.get("sparring_boards", 0) or 0)
    if n == 0:
        return None
    num_envs = int(config.get("num_envs", 12))
    first = num_curriculum_envs + int(config.get("opponent_pool_boards", 0) or 0)
    if n < 0 or first + n > num_envs:
        raise ValueError(f"sparring_boards {n} after {first} puzzle/finishing/pool boards exceeds num_envs {num_envs}")
    if not bool(config.get("shared_network", True)):
        raise ValueError("sparring_boards > 0 requires shared_network")
    if config.get("env_type", "sync") != "sync":
        raise ValueError("sparring_boards > 0 requires env_type sync (the engine reads each board's position)")
    from src.training.sparring import SparringBoards
    boards = SparringBoards(range(first, first + n), elo=int(config.get("sparring_elo", 1320)),
                            movetime=float(config.get("sparring_movetime", 0.02)),
                            engine=str(config.get("sparring_engine", "stockfish")),
                            seed=int(config.get("seed", 42)) + 4100)
    config["sparring_elo_used"] = boards.elo      # recorded in run.json with the rest of the config
    return boards


def resolve_finish_boards(config: Dict[str, Any], num_puzzle_envs: int):
    """Return (FinishCurriculum or None, num_finish_envs). `finish_boards` boards
    (after the puzzle boards) start k plies before a human checkmate with the winner
    to move and must win under a cap of k + `finish_cap_margin` plies (reverse
    curriculum, Florensa et al. 2017). Depth starts at `finish_depth_start`, rises
    by 2 up to `finish_depth_max` when the success rate over the last
    `finish_window` episodes reaches `finish_advance_rate`."""
    n = int(config.get("finish_boards", 0) or 0)
    if n == 0:
        return None, 0
    num_envs = int(config.get("num_envs", 12))
    if n < 0 or num_puzzle_envs + n > num_envs:
        raise ValueError(f"finish_boards must be in [0, {num_envs - num_puzzle_envs}], got {n}")
    source = config.get("finish_source", "human")
    if source == "mixed":
        mix = config.get("finish_mix") or {"technique": 0.5, "human": 0.5}
        parts, weights = [], []
        for name, w in mix.items():
            if name not in ("technique", "human"):
                raise ValueError(f"finish_mix keys must be technique/human, got {name!r}")
            sub, _ = resolve_finish_boards({**config, "finish_source": name}, num_puzzle_envs)
            parts.append(sub); weights.append(float(w))
        return MixedFinishSampler(parts, weights, seed=int(config.get("seed", 42)) + 2100), n
    if source == "technique":
        sets, caps = resolve_technique_sets(config)
        try:
            raw_mode = config.get("technique_curriculum", False)
            mode = {True: "levels", False: "off"}.get(raw_mode, raw_mode) if isinstance(raw_mode, bool) else str(raw_mode)
            sampler = TechniqueSampler(
                sets, caps, seed=int(config.get("seed", 42)) + 2000,
                mode=mode,
                level_start=int(config.get("technique_level_start", 0)),
                advance_rate=float(config.get("technique_advance_rate", 0.7)),
                window=int(config.get("technique_window", 40)),
                r_min=float(config.get("technique_r_min", 0.1)),
                r_max=float(config.get("technique_r_max", 0.9)),
                bucket_window=int(config.get("technique_bucket_window", 20)),
                replay_share=float(config.get("technique_replay_share", 0.2)),
                probe_share=float(config.get("technique_probe_share", 0.1)),
                warm_start=bool(config.get("technique_warm_start", True)),
            )
            state_path = Path(str(config.get("init_from", ""))) / "curriculum.json" if config.get("init_from") else None
            if state_path is not None and state_path.exists():
                import json as _json
                sampler.load_state(_json.loads(state_path.read_text()))
                print("curriculum state loaded from", state_path)
        except ValueError as e:
            raise ValueError(f"technique curriculum config: {e}") from e
        return sampler, n
    if source != "human":
        raise ValueError(f"finish_source must be 'human', 'technique' or 'mixed', got {source!r}")
    path = config.get("finish_train_file")
    if not path:
        raise ValueError("finish_boards > 0 requires finish_train_file")
    try:
        sampler = FinishCurriculum(
            load_finishes(path),
            depth_start=int(config.get("finish_depth_start", 2)),
            depth_max=int(config.get("finish_depth_max", 40)),
            advance_rate=float(config.get("finish_advance_rate", 0.6)),
            window=int(config.get("finish_window", 100)),
            cap_margin=int(config.get("finish_cap_margin", 20)),
            seed=int(config.get("seed", 42)) + 2000,
        )
    except ValueError as e:
        raise ValueError(f"finishing curriculum config: {e}") from e
    return sampler, n


def resolve_technique_sets(config: Dict[str, Any]):
    """`technique_sets`: material labels (strong side's pieces beyond the king, e.g.
    Q, R, RR, QR); `technique_caps`: plies allowed per label (defaults 40/60/40/40,
    about twice the perfect-play mate distance). Returns (sets, caps)."""
    sets = [str(x) for x in (config.get("technique_sets") or ["Q", "R", "RR", "QR"])]
    caps = {**DEFAULT_CAPS, **{str(k): int(v) for k, v in (config.get("technique_caps") or {}).items()}}
    for label in sets:
        if label not in caps:
            raise ValueError(f"technique_caps has no entry for {label!r}")
        if caps[label] < 2:
            raise ValueError(f"technique cap for {label!r} must be >= 2 plies")
    return sets, caps


def resolve_midgame_boards(config: Dict[str, Any], num_puzzle_envs: int):
    """`num_puzzle_envs` counts the puzzle and finishing boards that precede the
    mid-game boards."""
    """Return (FenSampler or None, num_midgame_envs). `midgame_boards` game boards
    start from FENs in `game_start_file` (mid-game human positions); they follow
    the puzzle boards and must fit within num_envs."""
    n = int(config.get("midgame_boards", 0) or 0)
    if n == 0:
        return None, 0
    num_envs = int(config.get("num_envs", 12))
    if n < 0 or num_puzzle_envs + n > num_envs:
        raise ValueError(f"midgame_boards must be in [0, {num_envs - num_puzzle_envs}], got {n}")
    path = config.get("game_start_file")
    if not path:
        raise ValueError("midgame_boards > 0 requires game_start_file")
    return FenSampler(load_fens(path), seed=int(config.get("seed", 42)) + 1000), n


def resolve_exploration(config: Dict[str, Any]):
    """Behaviour noise on curriculum boards (AlphaZero root noise carried into the
    PPO rollout): `explore_epsilon` in [0, 1) (0 = off), `explore_alpha` > 0
    (Dirichlet concentration, 0.3 for chess in Silver et al. 2017), `explore_boards`
    `puzzle` (puzzle boards only), `curriculum` (puzzle + finishing) or `all`.
    Returns None when off."""
    eps = float(config.get("explore_epsilon", 0.0) or 0.0)
    if not 0.0 <= eps < 1.0:
        raise ValueError(f"explore_epsilon must be in [0, 1), got {eps}")
    if eps == 0.0:
        return None
    alpha = float(config.get("explore_alpha", 0.3))
    if alpha <= 0:
        raise ValueError(f"explore_alpha must be > 0, got {alpha}")
    boards = config.get("explore_boards", "curriculum")
    if boards not in ("puzzle", "curriculum", "all"):
        raise ValueError(f"explore_boards must be 'puzzle', 'curriculum' or 'all', got {boards!r}")
    return {"epsilon": eps, "alpha": alpha, "boards": boards}


def resolve_guide(config: Dict[str, Any]):
    """Label-guided exploration: `guide_epsilon` in [0, 1) (0 = off), `guide_boards`
    `puzzle` | `curriculum` | `all`. The demonstrator is the puzzle key move, the
    human line on finishing boards, or a rules-engine mate. Mutually exclusive with
    `explore_epsilon` > 0."""
    eps = float(config.get("guide_epsilon", 0.0) or 0.0)
    if not 0.0 <= eps < 1.0:
        raise ValueError(f"guide_epsilon must be in [0, 1), got {eps}")
    if eps == 0.0:
        return None
    if float(config.get("explore_epsilon", 0.0) or 0.0) > 0:
        raise ValueError("guide_epsilon and explore_epsilon cannot both be > 0")
    boards = config.get("guide_boards", "curriculum")
    if boards not in ("puzzle", "curriculum", "all"):
        raise ValueError(f"guide_boards must be 'puzzle', 'curriculum' or 'all', got {boards!r}")
    return {"epsilon": eps, "boards": boards}


def resolve_punish(config: Dict[str, Any]):
    """Punisher (change punish-gifts): `punish_epsilon` in [0, 1) (0 = off),
    `punish_threshold` positive int (net material a capture must win, default 3),
    `punish_boards` `puzzle` | `curriculum` | `all` (default all)."""
    eps = float(config.get("punish_epsilon", 0.0) or 0.0)
    if not 0.0 <= eps < 1.0:
        raise ValueError(f"punish_epsilon must be in [0, 1), got {eps}")
    if eps == 0.0:
        return None
    threshold = int(config.get("punish_threshold", 3))
    if threshold < 1:
        raise ValueError(f"punish_threshold must be a positive integer, got {threshold}")
    boards = config.get("punish_boards", "all")
    if boards not in ("puzzle", "curriculum", "all"):
        raise ValueError(f"punish_boards must be 'puzzle', 'curriculum' or 'all', got {boards!r}")
    return {"epsilon": eps, "threshold": threshold, "boards": boards}


def resolve_referee(config: Dict[str, Any]):
    """`pool_referee: true` makes the frozen pool opponents always play a punishing move
    (rules mate, else a capture winning >= punish_threshold) when one exists. Requires
    opponent_pool_boards > 0."""
    if not config.get("pool_referee", False):
        return None
    if int(config.get("opponent_pool_boards", 0) or 0) <= 0:
        raise ValueError("pool_referee requires opponent_pool_boards > 0")
    threshold = int(config.get("punish_threshold", 3))
    if threshold < 1:
        raise ValueError(f"punish_threshold must be a positive integer, got {threshold}")
    return {"threshold": threshold}


def resolve_prior_kl(config: Dict[str, Any]):
    """Prior-KL anchoring (change prior-anchored-selfplay): `prior_kl_coef` >= 0 (default 0)
    weights `KL(pi_theta || pi_prior)` in every minibatch (loss form; arm KLPRIOR destabilised
    PPO), `prior_kl_beta` >= 0 (default 0) weights the per-ply reward penalty
    `-beta * log(pi(a)/prior(a))` (Ziegler form; arm ZIEGLER). The prior is the frozen
    checkpoint in `opponent_prior`. With a prior and coefficient 0 the KL is only measured
    (`mean_prior_kl`), so baseline runs show their drift; without a prior nothing is
    measured. A positive coefficient without a prior is an error."""
    coef = float(config.get("prior_kl_coef", 0.0) or 0.0)
    beta = float(config.get("prior_kl_beta", 0.0) or 0.0)
    if coef < 0 or beta < 0:
        raise ValueError(f"prior_kl_coef and prior_kl_beta must be >= 0, got {coef} / {beta}")
    path = config.get("opponent_prior")
    if not path:
        if coef > 0 or beta > 0:
            raise ValueError("prior_kl_coef / prior_kl_beta > 0 require opponent_prior (the network the KL is measured against)")
        return None
    prior, _, oriented, _ = load_models(path)
    if not oriented:
        raise ValueError("opponent_prior must be a shared-network checkpoint")
    return {"prior_model": freeze(prior), "prior_kl_coef": coef, "prior_kl_beta": beta}


def resolve_rehearsal(config: Dict[str, Any]):
    """Rehearsal (change rehearsal-ppo): `rehearsal_coef` > 0 (default 0 = off) with
    `rehearsal_file` (packed human positions) and `rehearsal_batch` (256): every minibatch step
    adds coef x CE(human move) on a fresh human minibatch (PPO-ptx)."""
    coef = float(config.get("rehearsal_coef", 0.0) or 0.0)
    if coef < 0:
        raise ValueError(f"rehearsal_coef must be >= 0, got {coef}")
    if coef == 0:
        return None
    path = config.get("rehearsal_file")
    if not path:
        raise ValueError("rehearsal_coef > 0 requires rehearsal_file")
    from src.training.rehearsal import HumanPositions
    positions = HumanPositions(path, seed=int(config.get("seed", 42)) + 7000,
                               limit=(int(config["rehearsal_limit"]) if config.get("rehearsal_limit") else None))
    return {"positions": positions, "coef": coef, "batch": int(config.get("rehearsal_batch", 256))}


def resolve_human_eval(config: Dict[str, Any]):
    """Fixed-set human-move evaluation (change rehearsal-ppo): `human_eval_file` and
    `human_eval_positions` (6000; 0 = off) -> callable(model) reporting human_top1 /
    human_kl_prior (vs the frozen `opponent_prior`, when set) / human_count."""
    path = config.get("human_eval_file")
    n = int(config.get("human_eval_positions", 6000) or 0)
    if not path or n <= 0:
        return None
    from src.training.rehearsal import HumanPositions
    from src.eval.human import evaluate_human
    fixed = HumanPositions(path, seed=0).fixed(n, seed=int(config.get("seed", 42)))
    prior = None
    if config.get("opponent_prior"):
        prior, _, oriented, _ = load_models(config["opponent_prior"])
        if not oriented:
            raise ValueError("opponent_prior must be a shared-network checkpoint")
        prior = freeze(prior)

    def run(model):
        if prior is not None and next(prior.parameters()).device != next(model.parameters()).device:
            prior.to(next(model.parameters()).device)
        return evaluate_human(model, fixed, prior)
    return run


def resolve_guards(config: Dict[str, Any]):
    """PPO guards (change ppo-guards): `target_kl` positive or null (default 0.02);
    `stop_below_prior` in (0, 1) or null (default 0.5, only with prior_eval_games > 0);
    `stop_patience` >= 1 (default 2)."""
    tk = config.get("target_kl", 0.02)
    if tk is not None:
        tk = float(tk)
        if tk <= 0:
            raise ValueError(f"target_kl must be > 0 or null, got {tk}")
    sbp = config.get("stop_below_prior", 0.5)
    if sbp is not None:
        sbp = float(sbp)
        if not 0 < sbp < 1:
            raise ValueError(f"stop_below_prior must be in (0, 1) or null, got {sbp}")
        if int(config.get("prior_eval_games", 0) or 0) <= 0:
            sbp = None                                   # no prior match: the alarm cannot fire
    patience = int(config.get("stop_patience", 2))
    if patience < 1:
        raise ValueError(f"stop_patience must be >= 1, got {patience}")
    return {"target_kl": tk, "stop_below_prior": sbp, "stop_patience": patience}


def resolve_layout_schedule(config: Dict[str, Any], num_puzzle_envs: int):
    """`layout_schedule: [{from_update, finish_boards, midgame_boards}, ...]`: board
    roles after the puzzle boards switch at those updates (boards beyond the three
    groups start from the opening). Validated against num_envs; empty by default."""
    schedule = config.get("layout_schedule") or []
    num_envs = int(config.get("num_envs", 12))
    out = []
    for entry in schedule:
        f, m, u = int(entry.get("finish_boards", 0)), int(entry.get("midgame_boards", 0)), int(entry["from_update"])
        if u < 1 or f < 0 or m < 0 or num_puzzle_envs + f + m > num_envs:
            raise ValueError(f"layout_schedule entry {entry} does not fit num_envs={num_envs} "
                             f"with {num_puzzle_envs} puzzle boards or has from_update < 1")
        if f > 0 and not config.get("finish_train_file"):
            raise ValueError("layout_schedule with finish_boards > 0 requires finish_train_file")
        if m > 0 and not config.get("game_start_file"):
            raise ValueError("layout_schedule with midgame_boards > 0 requires game_start_file")
        out.append({"from_update": u, "finish_boards": f, "midgame_boards": m})
    return out


def resolve_max_plies(config: Dict[str, Any]):
    """`max_plies`: game boards end as a draw after this many plies (AlphaZero
    terminated over-long games as draws); null/absent = no cap."""
    value = config.get("max_plies")
    if value is None:
        return None
    value = int(value)
    if value < 2:
        raise ValueError(f"max_plies must be >= 2 or null, got {value}")
    return value


def resolve_eval_interval(config: Dict[str, Any]) -> int:
    interval = int(config.get("eval_interval", 50))
    if interval <= 0:
        raise ValueError(f"eval_interval must be a positive integer, got {interval}")
    return interval


from src.model.device import resolve_device
from src.model.checkpoints import load_models, save_model, save_models  # noqa: E402  (re-exported)


def set_seed(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def _create_envs(env_type: str, num_envs: int, start_sampler=None, num_puzzle_envs=0, max_plies=None,
                 game_start_sampler=None, num_midgame_envs=0, finish_sampler=None, num_finish_envs=0):
    if env_type == "async":
        return OpenSpielAsyncVectorEnv(num_envs, start_sampler, num_puzzle_envs, max_plies,
                                       game_start_sampler, num_midgame_envs, finish_sampler, num_finish_envs)
    elif env_type == "sync":
        return OpenSpielVectorEnv(num_envs, start_sampler, num_puzzle_envs, max_plies,
                                  game_start_sampler, num_midgame_envs, finish_sampler, num_finish_envs)
    else:
        raise ValueError(f"Unknown env_type: {env_type}")


def run_training_from_config(config: Dict[str, Any]) -> Dict[str, Any]:
    num_envs = config.get("num_envs", 12)
    max_updates = config.get("max_updates", 30000)
    steps = config.get("steps_per_update", 15)
    lr = config.get("learning_rate", 1e-4)
    seed = config.get("seed", 42)
    lr_decay_interval = config.get("lr_decay_interval", 100)
    lr_decay_factor = float(config.get("lr_decay_factor", 0.5))
    min_lr = float(config.get("min_lr", 3e-5))
    if min_lr > lr:
        raise ValueError(f"min_lr ({min_lr}) must not exceed learning_rate ({lr}); the rate would jump up")
    env_type = config.get("env_type", "sync")
    terminal_rewards = config.get("terminal_rewards", {"win": 2.0, "loss": -2.0, "draw": -0.5})
    gamma = config.get("gamma", 0.99)
    entropy_coef = config.get("entropy_coef", 0.01)
    grad_clip = config.get("grad_clip", 1.0)
    shaping_scale = resolve_shaping(config)
    start_sampler, num_puzzle_envs = resolve_puzzle_boards(config)
    terminal_rewards = {**terminal_rewards, "puzzle_miss": float(config.get("puzzle_miss_reward", 0.0))}
    eval_fn = resolve_eval_fn(config)
    eval_interval = resolve_eval_interval(config)
    log_interval = int(config.get("log_interval", 10))
    algorithm = resolve_algorithm(config)
    max_plies = resolve_max_plies(config)
    finish_sampler, num_finish_envs = resolve_finish_boards(config, num_puzzle_envs)
    game_start_sampler, num_midgame_envs = resolve_midgame_boards(config, num_puzzle_envs + num_finish_envs)
    layout_schedule = resolve_layout_schedule(config, num_puzzle_envs)
    explore = resolve_exploration(config)
    guide = resolve_guide(config)
    punish = resolve_punish(config)
    referee = resolve_referee(config)
    guards = resolve_guards(config)
    prior_kl = resolve_prior_kl(config)
    rehearsal = resolve_rehearsal(config)
    pool = resolve_opponent_pool(config, num_puzzle_envs + num_finish_envs)
    sparring = resolve_sparring(config, num_puzzle_envs + num_finish_envs)
    exploiter_spec = resolve_exploiter(config, num_puzzle_envs + num_finish_envs)
    ppg = resolve_ppg(config)
    replay = resolve_replay(config)
    rnd = resolve_rnd(config)
    reply_aux_coef = resolve_reply_aux(config)
    mmd = resolve_mmd(config)
    sil = resolve_sil(config)
    if any(e["finish_boards"] > 0 for e in layout_schedule) and finish_sampler is None:
        finish_sampler = resolve_finish_boards({**config, "finish_boards": 1}, num_puzzle_envs)[0]
    if any(e["midgame_boards"] > 0 for e in layout_schedule) and game_start_sampler is None:
        game_start_sampler = resolve_midgame_boards({**config, "midgame_boards": 1}, num_puzzle_envs)[0]

    set_seed(seed)

    envs = _create_envs(env_type, num_envs, start_sampler, num_puzzle_envs, max_plies,
                        game_start_sampler, num_midgame_envs, finish_sampler, num_finish_envs)
    shared = bool(config.get("shared_network", True))
    init_from = config.get("init_from")
    fresh_params = set()
    if init_from:
        # Continue training from a saved checkpoint directory (newest file wins).
        w0, b0, oriented, paths = load_models(init_from)
        if shared != oriented:
            raise ValueError(
                f"init_from {init_from} holds a {'shared' if oriented else 'two-network'} "
                f"checkpoint but shared_network={shared}"
            )
        white_model = w0
        black_model = None if shared else b0
        vh = value_head_config(config)
        if vh and int(getattr(w0, "value_bins", 1)) != vh["value_bins"]:
            # A different value head (e.g. a scalar checkpoint into HL-Gauss): keep every matching tensor.
            if not shared:
                raise ValueError("value_bins change on init_from needs the shared network")
            from src.model.checkpoints import load_matching
            white_model = ChessPolicyProbs(num_filters=w0.num_filters, num_blocks=w0.num_blocks,
                                           norm=getattr(w0, "norm", "batch"), **vh)
            fresh = load_matching(white_model, w0.state_dict())
            fresh_params = set(fresh)
            if int(getattr(w0, "value_bins", 1)) == 1:
                from src.model.checkpoints import map_scalar_value_head
                map_scalar_value_head(white_model, w0.state_dict())
                print("value head warm-started from the scalar head:", fresh)
            else:
                print("value head re-initialised:", fresh)
        print("initialised from", paths)
    else:
        arch = {"num_filters": int(config.get("num_filters", 128)), "num_blocks": int(config.get("num_blocks", 10)),
                "norm": str(config.get("norm", "batch")), **value_head_config(config)}
        white_model = ChessPolicyProbs(**arch)
        black_model = None if shared else ChessPolicyProbs(**arch)
    if reply_aux_coef > 0 and not hasattr(white_model, "reply_head"):
        # Change opponent-reply-aux: the same network plus a zero-initialised reply head.
        from src.model.checkpoints import architecture_of, load_matching
        with_head = ChessPolicyProbs(**{**architecture_of(white_model.state_dict()), "reply_head": True})
        fresh_params |= set(load_matching(with_head, white_model.state_dict()))
        white_model = with_head
    device = resolve_device(config.get("device", "auto"))
    white_model.to(device)
    if black_model is not None:
        black_model.to(device)
    if pool is not None:
        for _, member in pool.pool.members:
            member.to(device)
    if prior_kl is not None:
        prior_kl["prior_model"].to(device)
    print("device", device)
    exploiter = None
    if exploiter_spec is not None:
        from src.training.exploiter import ExploiterBoards
        exploiter = ExploiterBoards(exploiter_spec["board_ids"], white_model, lr=lr, window=exploiter_spec["window"],
                                    reset_score=exploiter_spec["reset_score"], timeout=exploiter_spec["timeout"],
                                    seed=exploiter_spec["seed"])
    # A reply head gets its own Adam group, added after the restore below, so B64-style optimizer state (one group
    # without the head) still loads.
    reply_params = list(white_model.reply_head.parameters()) if hasattr(white_model, "reply_head") else []
    _reply_ids = {id(p) for p in reply_params}
    optimizer_white = torch.optim.Adam([p for p in white_model.parameters() if id(p) not in _reply_ids], lr=lr)
    # Continuations (change ppo-guards follow-up): restore the Adam moments when the start
    # checkpoint carries them and `resume_optimizer` is not false; a fresh Adam takes its
    # largest-possible per-parameter steps first, which a sharp policy may not survive.
    opt_path = Path(str(init_from)) / "optimizer.pth" if init_from else None
    if opt_path is not None and opt_path.exists() and config.get("resume_optimizer", True) and shared:
        try:
            saved_opt = torch.load(opt_path, map_location="cpu")
            if reply_params and len(saved_opt["param_groups"]) == 2:      # saved by a run that had the head
                optimizer_white.add_param_group({"params": reply_params})
                reply_params = []
            optimizer_white.load_state_dict(saved_opt)
            for group in optimizer_white.param_groups:
                group["lr"] = lr
            # Re-initialised tensors (a new value head) start with fresh Adam moments; the rest keep theirs.
            for name, param in white_model.named_parameters():
                if name in fresh_params:
                    optimizer_white.state.pop(param, None)
            print("optimizer state restored from", opt_path)
        except Exception as ex:                       # architecture or param-count mismatch
            print("optimizer state not restored:", ex)
    if reply_params:
        optimizer_white.add_param_group({"params": reply_params, "lr": lr})
    # Shared: one network for both colours, observations oriented to the mover.
    optimizer_black = None if shared else torch.optim.Adam(black_model.parameters(), lr=lr)
    if eval_fn is not None:
        eval_puzzles_fn = eval_fn
        eval_fn = lambda w, b: eval_puzzles_fn(w, b, oriented=shared)

    try:
        logs, losses, white_model, black_model = run_chess_training(
            envs, white_model, black_model,
            optimizer_white, optimizer_black,
            steps=steps, episodes=max_updates,
            lr_decay_interval=lr_decay_interval,
            lr_decay_factor=lr_decay_factor,
            min_lr=min_lr,
            terminal_rewards=terminal_rewards,
            gamma=gamma,
            entropy_coef=entropy_coef,
            grad_clip=grad_clip,
            shaping_scale=shaping_scale,
            eval_fn=eval_fn,
            eval_interval=eval_interval,
            log_interval=log_interval,
            algorithm=algorithm,
            layout_schedule=layout_schedule,
            explore=explore,
            guide=guide,
            pool=pool,
            sil=sil,
            punish=punish,
            referee=referee,
            prior_kl=prior_kl,
            rehearsal=rehearsal,
            bn_refresh=bool(config.get("bn_refresh", False)),
            progress_path=config.get("progress_file"),
            **guards,
            sparring=sparring,
            exploiter=exploiter,
            ppg=ppg,
            value_warmup_updates=int(config.get("value_warmup_updates", 0) or 0),
            replay=replay,
            rnd=rnd,
            reply_aux_coef=reply_aux_coef,
            mmd=mmd,
        )
    finally:
        if sparring is not None:
            sparring.close()

    sampler_state = finish_sampler.state() if hasattr(finish_sampler, "state") else None
    return {
        "logs": logs,
        "losses": losses,
        "white_model": white_model,
        "black_model": black_model,
        "shared": shared,
        "model": white_model if shared else None,
        "optimizer": optimizer_white if shared else None,
        "curriculum_state": sampler_state,
        "exploiter": exploiter.model if exploiter is not None else None,
        "exploiter_events": exploiter.events if exploiter is not None else None,
    }


def main():
    import yaml
    import argparse

    parser = argparse.ArgumentParser(description="Train chess RL agent")
    parser.add_argument("--config", type=str, default="src/configs/train_default.yaml")
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--env-type", type=str, choices=["sync", "async"])
    parser.add_argument("--save-dir", type=str, default=None,
                        help="Directory to write white/black checkpoints after training")

    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.max_updates:
        config["max_updates"] = args.max_updates
    if args.seed:
        config["seed"] = args.seed
    if args.env_type:
        config["env_type"] = args.env_type

    result = run_training_from_config(config)
    print(f"Training complete. Processed {len(result['logs'])} log entries.")
    if args.save_dir:
        if result["shared"]:
            paths = [save_model(result["model"], args.save_dir, config["max_updates"])]
        else:
            paths = save_models(
                result["white_model"], result["black_model"], args.save_dir, config["max_updates"]
            )
        print("Saved:", ", ".join(str(p) for p in paths))
    return result


if __name__ == "__main__":
    main()
