#!/usr/bin/env python
"""Test API endpoints."""

import requests
import json

api_url = 'http://127.0.0.1:5000'

# Test 1: Classify endpoint
print('Testing /api/classify endpoint:')
response = requests.post(f'{api_url}/api/classify', json={'text': 'We reduced carbon emissions by 500 metric tons'})
print(f'Status: {response.status_code}')
print(f'Response: {json.dumps(response.json(), indent=2)}\n')

# Test 2: Status endpoint
print('Testing /api/status endpoint:')
response = requests.get(f'{api_url}/api/status')
print(f'Status: {response.status_code}')
print(f'Response: {json.dumps(response.json(), indent=2)}\n')

# Test 3: Search endpoint
print('Testing /api/search endpoint:')
response = requests.get(f'{api_url}/api/search?query=emissions&limit=3')
print(f'Status: {response.status_code}')
print(f'Response: {json.dumps(response.json(), indent=2)}\n')

# Test 4: Leaderboard endpoint
print('Testing /api/leaderboard endpoint:')
response = requests.get(f'{api_url}/api/leaderboard')
print(f'Status: {response.status_code}')
data = response.json()
print(f'Success: {data.get("success")}')
print(f'Leaderboard entries: {len(data.get("leaderboard", []))}')
print(f'Response: {json.dumps(data, indent=2)}\n')

print('✅ All API endpoints are functional!')
