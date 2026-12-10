# Deployment

Three containers, one shared price table.

| Piece | Container | Memory | Notes |
| --- | --- | --- | --- |
| `app/` (listing, price, chat, vision) | one image | ~700 MB with vision | vision alone is about 660 MB, which does not fit a 512 MB free tier |
| `telegram_demo/` | optional | small | test front end only, not part of the product |

## The unified app

```bash
docker build -t barter-ai .
docker run -p 8000:8000 barter-ai
```

Environment: none required. `VISION_ARTIFACTS` overrides where the photo service looks for its
files.

## Search and voice

That service is in `waledlagmy00991/bikia-ai-service` with its own compose files and Dockerfiles.

```bash
git clone https://github.com/waledlagmy00991/bikia-ai-service
cd bikia-ai-service
cp .env.example .env      # set AI_SERVICE_API_KEY to a strong random value
docker compose up -d --build
```

Every route except `/health` requires `Authorization: Bearer <AI_SERVICE_API_KEY>`. The key
belongs in the backend's environment, never in a browser bundle. The compose file binds to
loopback on purpose: put a reverse proxy with HTTPS in front.

For Azure Container Apps with a T4 GPU profile (`Consumption-GPU-NC8as-T4`), use
`Dockerfile.gpu` and set `WHISPER_MODEL_SIZE=turbo`, `WHISPER_DEVICE=cuda`,
`WHISPER_COMPUTE_TYPE=float16`, `WHISPER_PRELOAD=true`. Keep one warm replica: scale-to-zero
saves idle cost but pays the model load on the next request. Mount persistent storage at
`/cache/huggingface` so Whisper is not downloaded on every restart.

## Free-tier reality

- Render's free 512 MB plan runs pricing, the bot and the listing path.
- The vision service needs about 660 MB resident, so it needs a paid tier or a container host
  that gives more.
- The search service with Whisper needs a CPU with headroom or a GPU for acceptable voice
  latency, which is why it is a separate deployment.

## What the backend has to do

1. Call `POST /listing/analyze` when a seller submits text, and `POST /vision/predict` when
   there is a photo. Show the hint as a hint: `production_validated` is always false.
2. Treat `cannot_say` and `abstained` as normal answers, not errors.
3. For search, keep the listing index current through `POST /ai/index-listing` and
   `DELETE /ai/index-listing/{id}`, and fall back to the normal search if the service is down.
4. For voice, proxy the audio through the backend so the service key never reaches a browser.
