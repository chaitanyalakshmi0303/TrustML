import json
from trustml.core import train

if __name__ == "__main__":
    _, m = train()
    print(json.dumps({k: v for k, v in m.items() if k not in ("reliability", "risk_coverage")}, indent=2))
