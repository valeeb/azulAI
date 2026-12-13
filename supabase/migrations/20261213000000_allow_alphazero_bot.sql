-- The fast search bot's records must be accepted by the private replay store.
alter table public.azul_games
    drop constraint if exists azul_games_bot_name_check;

alter table public.azul_games
    add constraint azul_games_bot_name_check
    check (bot_name in ('heuristic', 'heuristic-v2', 'alphazero', 'random', 'checkpoint'));
