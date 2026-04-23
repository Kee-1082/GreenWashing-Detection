#!/usr/bin/env python
"""Test dashboard endpoint."""

import requests

r = requests.get('http://127.0.0.1:5000/')
print(f'Dashboard Status: {r.status_code}')
print(f'Has HTML: {"<html" in r.text.lower() or "<!doctype" in r.text.lower()}')
print(f'Content length: {len(r.text)} bytes')
print(f'First 200 chars: {r.text[:200]}')
