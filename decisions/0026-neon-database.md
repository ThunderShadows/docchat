# 0026. Neon database: Singapore, pooled string for the app, owner role, a read-only check script

- **Status:** Accepted
- **Date:** 2026-12-22 (Asia/Calcutta)
- **Notion task:** Deploy database on Neon (free) (Order 24)
- **Decided by:** Sumanth

## Context
The deployed app needs a free Postgres with pgvector. Neon's Free plan (read on 2026-12-22 from neon.com/docs/introduction/plans and neon.com/pricing): $0 and no credit card, 1 GB storage and 100 CU-hours a month per project, up to 2 CU, 5 GB egress a month, compute suspends after 5 minutes idle and this cannot be turned off, 6 hours of point-in-time restore. Going over the limits suspends compute or fails writes; nothing bills automatically and the docs say no data is deleted. The regions page also says Free projects inactive for 90+ days may be deleted (the pricing page says they are not paused), to be confirmed before leaving the demo idle for months.
- pgvector is available on every plan (`CREATE EXTENSION IF NOT EXISTS vector;`); HNSW with `vector_cosine_ops` is supported. The existing `001_init.sql` already does both. The docs do not state the Postgres versions offered, the default pgvector version, or which role may create the extension; the migration run will show it.
- Neon offers Singapore (`aws-ap-southeast-1`) but not Mumbai. Render lists Singapore too (its page does not say the free tier is restricted by region). A region cannot be changed after creation on either service.
- Neon has a direct endpoint and a pooled one (`-pooler` in the host, PgBouncer in transaction mode). The pooler supports protocol-level prepared statements (PgBouncer 1.22+), which psycopg 3 uses; it does not support session `SET`, advisory locks or `LISTEN`. The app uses none of those (checked with grep). Neon recommends the pooled string for apps and the direct one for migrations and dumps.
- The first connection after the compute suspends takes a few hundred milliseconds to a few seconds and can fail; Render's free service also needs about a minute to wake after 15 minutes idle.
- The backend tests create and drop `docchat_test` on the server that `DATABASE_URL` points to (ADR 0012), so `DATABASE_URL` must keep pointing at the local database on the laptop.

## Options
1. **Region.** (A) Singapore for Neon and Render. (B) Frankfurt, Oregon or Virginia.
2. **Endpoint.** (A) Pooled string for the app, direct string for migrations. (B) Direct for both.
3. **Role.** (A) Default owner role for everything. (B) A separate least-privilege role for the deployed app.
4. **Check.** (A) A small read-only script. (B) Only `psql` one-liners in this ADR.

## Decision
- **Region: A.** Singapore (`aws-ap-southeast-1`) for the Neon project, and Singapore again for the Render service in task 25. It is the closest region to Sumanth, and the database and backend sit together. If Render's free tier turns out not to offer Singapore, the (still empty) Neon project is recreated in the region Render offers.
- **Endpoint: A.** The deployed app uses the pooled string; the migration and any admin work use the direct string. In task 25 the API flow is tested against the pooled endpoint, and psycopg's server-side prepared statements (`prepare_threshold`) are switched off only if something fails.
- **Role: A.** The default owner role that Neon creates is used for everything, with a database named `docchat`. A least-privilege application role is a later hardening step, not part of this task.
- **Check: A.** `backend/scripts/check_db.py` connects with psycopg (the app's driver) in a read-only transaction and reports PASS or FAIL for each fact.
- **Secrets.** The Neon connection strings are secrets. On the laptop the direct string lives only in the git-ignored `.env` as `NEON_DATABASE_URL` (a name the app's settings ignore, and not `DATABASE_URL`, so tests and local development never touch Neon). The pooled string goes only into Render's environment settings in task 25. Neither string is ever printed in chat, ADRs, notes, logs or Notion. If one leaks, the password is reset in the Neon console.

## Consequences
- Good: a free, no-card database with the same pgvector and migration as local; migrations stay plain SQL through `psql` (ADR 0006); the check script gives a repeatable proof that TLS is on, the extension, tables and HNSW index exist, and a vector query works.
- Bad / risks:
  - The owner string can drop everything, so a leak is serious; the Render environment is the one place it must live.
  - Cold starts add a delay and a possible first-connection failure on top of Render's own wake-up; task 25 needs a connect timeout and one retry, and the README must say so.
  - The 1 GB and 100 CU-hour limits are per project; the demo stays small.
  - If Neon does not offer Postgres 18, production runs an older major version than the local image (pg18); noted at creation.
  - Free projects inactive for a long time may be deleted; the migration is re-runnable, but documents would have to be uploaded again.
- Follow-ups: task 25 (pooled string in Render, connect timeout and retry, prepared-statement test), README free-tier note (task 28 onward), an optional least-privilege role.

## Links
- Official docs: https://neon.com/docs/introduction/plans , https://neon.com/docs/introduction/regions , https://neon.com/docs/extensions/pgvector , https://neon.com/docs/connect/connection-pooling , https://neon.com/docs/connect/connect-from-any-app , https://render.com/docs/regions , https://render.com/docs/free
- Related ADRs: 0005 (HNSW cosine), 0006 (plain SQL migrations with psql), 0011 (one connection per request), 0012 (test database), 0025 (CI)

## Addendum 2026-12-22: first run on Neon, and why the TLS check reads libpq (not `pg_stat_ssl`)
Written after the Neon project was created and checked; the four decisions above are unchanged.

- **What was created.** A Free project `docchat` in AWS Asia Pacific 1 (Singapore), Postgres 18 (the same major version as the local image, so the version-mismatch risk above did not occur), database `docchat`, with only the Postgres service switched on. Neon named the owner role `docchat_owner`. No card was asked for at any point (Sumanth, 2026-12-22). `001_init.sql` ran through `psql` on the direct endpoint without errors, so the default owner role is allowed to create the `vector` extension (pgvector 0.8.7).
- **The first check run failed one line.** `check_db.py` reported "TLS: NOT encrypted" although the string had `sslmode=require` and everything else passed. The cause was the check, not the connection: it read the server-side view `pg_stat_ssl`, and Neon's proxy ends the client's TLS connection, so the database compute reports "off" whatever the client link is.
- **Change.** The TLS check now asks libpq on the client side (`conn.pgconn.ssl_in_use`). psycopg's binary build exposes only that yes/no, so protocol and cipher are not shown. A test covers the Neon case (libpq says encrypted while `pg_stat_ssl` says off).
- **Result after the change.** All six checks pass on the direct endpoint: PostgreSQL 18.7, TLS encrypted, pgvector 0.8.7, tables `chunks`, `documents`, `queries` (all empty), the HNSW cosine index, and a vector distance query. The first connection took 0.63 s and a later one 0.34 s.
- **Limit that remains.** `sslmode=require` encrypts the link but does not verify the server certificate; `verify-full` would, and is left for the deploy tasks if wanted. The pooled endpoint has not been tested yet; that is task 25.
