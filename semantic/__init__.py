"""Semantic listing search for the AI service: embed, index, rank, refresh.

Nothing here touches the platform's own repository. It reads their public listing
endpoint, keeps a local vector index, and answers a ranked query. The bot calls the
endpoint over HTTP; it never embeds anything itself.
"""
