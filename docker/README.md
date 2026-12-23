# Docker deployment

There are two images:

- `Dockerfile.postgres` - holding the database. It copies a local SQL dump and 
  loads it on first start.
- `Dockerfile` - installs `miradb`. The app and the MCP server both use this 
  image. `docker-compose.yml` sets a different entrypoint for each service.

With `docker compose`, three services are run:

- `db` - Database on port `5433` maps to container port `5432`.
- `app` - Gunicorn running the main web app.
- `mcp` - Streamable HTTP MCP server.

## Prerequisites

- `mira_db.sql` - plain SQL dump available in build context in this directory.
- Docker and Docker Compose

## Build the database image

The dump, `mira_db.sql` is copied into the image at build time and loaded on 
first container start.

A script, `test_build_db_docker.sh`, has been made to do a standalone build of 
the db container, start it, print table statistics and then stop the container.
```bash
cd docker
./test_build_db_docker.sh
```

or, just build the image without printing the statistics:
```bash
cd docker
VERIFY=0 ./test_build_db_docker.sh
```

Optional: tag the database image with a version tag for release:
```bash
IMAGE_TAG=miradb.postgres:2026-05 ./test_build_db_docker.sh
```

## Run the stack

To build and run the full stack from the `docker` directory:
```bash
cd docker
docker compose up --build
```

Once the stack is started, you can open the landing page in a browser and
connect a client to the same MCP URL:
- App: http://localhost:8003 (redirects to `/explorer`)
- MCP: http://localhost:8004/mcp (a browser GET shows the landing page; the same
  URL is the Streamable HTTP MCP endpoint)

The explorer's banner links to the MCP landing page at `/mcp` on its own host,
which is where the load balancer sends `/mcp*` in production. When nothing
routes `/mcp` to the MCP server, set `MIRADB_MCP_URL` on the `app` service to
its address. The dev stack does this (`http://localhost:8014/mcp`); for the
base stack run locally, use `http://localhost:8004/mcp`.

The database connection is configured via `MIRADB_DB_*` in `docker-compose.yml`.

## DB dump update

Replace `mira_db.sql` with the new dump, then rebuild the database image. From
the `docker/` directory:

```bash
# 1. Rebuild the db image (re-copy mira_db.sql into the image)
docker compose build db

# If the image still looks stale, force a clean rebuild:
# docker compose build --no-cache db

# 2. Remove containers and the old DB volume (with -v), then start the stack
docker compose down -v
docker compose up -d
```

The above commands in one line:
```bash
docker compose build db && docker compose down -v && docker compose up -d
```

Optional: build and verify outside Compose, then run the stack:

```bash
./test_build_db_docker.sh && docker compose down -v && docker compose up -d
```

### Get row counts from the database

The following SQL query can be used to verify the row counts in the tables 
after the new dump is loaded.

```bash
docker compose exec db psql -U postgres -d mira_db -c \
  "SELECT 'extraction_method' AS t, count(*) FROM extraction_method
   UNION ALL SELECT 'mira_template_models', count(*) FROM mira_template_models
   UNION ALL SELECT 'ode_expressions', count(*) FROM ode_expressions
   UNION ALL SELECT 'text_contents', count(*) FROM text_contents
   UNION ALL SELECT 'text_references', count(*) FROM text_references;"
```

If counts or the landing page at `/explorer` still reflect the old data, an old 
volume was reused - run `docker compose down -v` again before `up`.

## Replace production with the dev stack

A common situation is running the dev stack alongside the production stack for
testing purposes before promoting it to production. Below is a guide to 
promoting an existing dev stack to production.

Assume the dev stack is running as a result of the following command:
```bash
docker compose -p <dev name> -f docker-compose.yml -f docker-compose.dev.yml up --build -d
```

To promote it, retag the `:dev` images as `:latest` and restart production from
`docker-compose.yml` alone with the retagged images. In the `docker/` directory:
```bash
# 0. Double check production's and dev's project names (the `-p` flag values):
# the NAME column of `docker compose ls`. The default is 'docker' (the 
# directory name). If it is anything else, e.g. miradb-mcp, add `-p <name>` to
# the `ps` in step 1 and the `down` commands in step 2 and 4. Start step 5
# without `-p` so production moves to the default name.
docker compose ls

# 1. Keep the current production images for rollback. Double check image tags
# of currently running deployment with `docker compose ps` (optionally with
# `-p <name>`) or `docker ps`. Use actual image tags if different from 'latest'.
docker tag miradb.postgres:latest miradb.postgres:prev
docker tag miradb.app:latest      miradb.app:prev
docker tag miradb.mcp:latest      miradb.mcp:prev

# 2. Stop the dev stack (edit the `-p` value as needed)
docker compose -p miradb-dev -f docker-compose.yml -f docker-compose.dev.yml down -v

# 3. Point the production tags at the dev builds
docker tag miradb.postgres:dev miradb.postgres:latest
docker tag miradb.app:dev      miradb.app:latest
docker tag miradb.mcp:dev      miradb.mcp:latest

# 4. Stop production and remove the old DB volume by adding the -v flag. Add `-p`
# if needed.
docker compose down -v

# 5. Start production on the new images without rebuilding
docker compose up -d --no-build

# 6. Check the status and logs of the new deployment
docker compose ps
docker compose logs -f
```

The database contents come from the `miradb.postgres` image, so production now
serves the dump baked into the dev db image. The `-v` in step 4 matters: without
it the old data volume can be reused and the new dump is never loaded.

### Rolling back the changes

To roll back to the previous production deployment, retag the `:prev` images as
`:latest` and repeat steps 4 and 5:
```bash
docker tag miradb.postgres:prev miradb.postgres:latest
docker tag miradb.app:prev      miradb.app:latest
docker tag miradb.mcp:prev      miradb.mcp:latest

docker compose down -v
docker compose up -d --no-build
```

The same commands as a one-liner:
```bash
docker tag miradb.postgres:prev miradb.postgres:latest && docker tag miradb.app:prev miradb.app:latest && docker tag miradb.mcp:prev miradb.mcp:latest && docker compose down -v && docker compose up -d --no-build
```

## Files in this directory

| File                      | Purpose                                                         |
|---------------------------|-----------------------------------------------------------------|
| `Dockerfile.postgres`     | Postgres 17 + dump in `initdb.d`                                |
| `Dockerfile`              | App and MCP image; entrypoints are set per service in Compose   |
| `docker-compose.yml`      | `db`, `app`, and `mcp` on `miradb_net`                          |
| `docker-compose.dev.yml`  | Dev override: `:dev` image tags and ports `8013`/`8014`         |
| `test_build_db_docker.sh` | `docker build` for DB image + optional table-count verification |
