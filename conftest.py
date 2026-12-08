"""Force the offline mock provider for every test so tests never hit the real API."""
import os
os.environ["PROVIDER"] = "mock"
