-- Web game records are private. Only the Render backend's service-role key
-- can read or write this table; never put that key in GitHub Pages or the repo.
create table if not exists public.azul_games (
    game_id text primary key check (game_id ~ '^[0-9a-f]{32}$'),
    seed bigint not null check (seed >= 0),
    starting_player smallint not null check (starting_player in (0, 1)),
    human_player smallint not null check (human_player in (0, 1)),
    bot_name text not null check (bot_name in ('heuristic', 'random', 'checkpoint')),
    engine_version text not null,
    bot_version text not null,
    dataset_version smallint not null check (dataset_version > 0),
    status text not null check (status in ('in_progress', 'completed', 'truncated', 'abandoned')),
    max_actions integer not null check (max_actions > 0),
    total_actions integer not null default 0 check (total_actions >= 0),
    actions jsonb not null default '[]'::jsonb check (jsonb_typeof(actions) = 'array'),
    bot_rng_state jsonb,
    final_scores integer[],
    winners smallint[],
    replay_valid boolean not null default true,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    completed_at timestamptz
);

create index if not exists azul_games_status_created_at_idx
    on public.azul_games (status, created_at);

alter table public.azul_games enable row level security;
revoke all on table public.azul_games from anon, authenticated;
grant select, insert, update on table public.azul_games to service_role;

comment on table public.azul_games is
    'Private, anonymized Azul web game replays used to build verified training examples.';
