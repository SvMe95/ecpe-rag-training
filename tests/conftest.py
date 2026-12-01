"""Shared test setup: every test runs offline, without network or API key."""

import os

os.environ["TRAINING_OFFLINE"] = "1"
