"""Every service this process serves, one entry each.

    name       what /health calls it
    prefix     where it is mounted
    file       the FastAPI app to mount, relative to the repository root
    module     the name it is imported under (must be unique)

Adding a model means adding one line here. A service that fails to import is
recorded as unavailable and the rest of the process keeps running.
"""

MODELS = [
    {
        'name': 'listing',
        'prefix': '/listing',
        'file': 'integration/api.py',
        'module': 'barter_listing_api',
    },
    {
        'name': 'vision',
        'prefix': '/vision',
        'file': 'vision/service/main.py',
        'module': 'barter_vision_service',
    },
]

# Endpoints written directly in this process, because the service behind them
# is a standard-library HTTP server rather than an ASGI app.
NATIVE = ['price', 'chat']
