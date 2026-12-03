"""Validate an exported package without reading production sources."""
import argparse
import json
from .package import PUBLIC_PACKAGE_FORMAT, Sources, load_package

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path')
    p.add_argument('--audit-sources', action='store_true')
    a = p.parse_args()
    q, an, s, m = load_package(a.path)
    if a.audit_sources:
        if m.get('package_format') == PUBLIC_PACKAGE_FORMAT:
            p.error('Source audit requires an internal package with source provenance')
        sources = Sources(); sources.artifacts = m['source_artifacts']
        sources.audit(q, an)
    print(json.dumps(m['counts'], ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
