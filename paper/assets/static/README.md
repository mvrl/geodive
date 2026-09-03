# Static figure sources

This directory contains the small static sources used by the figure builder. Larger sources remain external; `paper/artifacts/static_manifest.json` records their paths, sizes, and checksums. Restore a required source at the matching relative path before rendering. The figure builder validates every available file and fails when a required source is absent or changed.
