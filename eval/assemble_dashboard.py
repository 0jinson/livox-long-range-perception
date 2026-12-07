#!/usr/bin/env python3
"""Inject dashboard_data.json into the template -> self-contained dashboard.html."""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--template', default='eval/dashboard_template.html')
ap.add_argument('--data', default='eval/out/dashboard_data.json')
ap.add_argument('--out', default='eval/dashboard.html')
a = ap.parse_args()

with open(a.template) as f:
    html = f.read()
with open(a.data) as f:
    data = f.read()

marker = '/*__DATA__*/{}'
assert marker in html, 'template marker missing'
html = html.replace(marker, data)
with open(a.out, 'w') as f:
    f.write(html)
print(f'-> {a.out}  ({len(html)/1e6:.2f} MB)')
