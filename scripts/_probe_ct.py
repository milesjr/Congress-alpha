"""Quick probe — parse trade objects from a Capitol Trades page."""
import json
import re
import urllib.request

HDRS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Accept": "text/html",
}

url = "https://www.capitoltrades.com/trades?politician=P000197&pageSize=50"
req = urllib.request.Request(url, headers=HDRS)
with urllib.request.urlopen(req, timeout=20) as r:
    html = r.read().decode("utf-8", "replace")

# Extract every self.__next_f.push payload (the streaming chunks)
push_re = re.compile(r'self\.__next_f\.push\(\[\d+,"((?:[^"\\]|\\.)*)"\]\)', re.S)
pushes = push_re.findall(html)
print(f"pushes: {len(pushes)}")

big = "".join(pushes)
# unescape JS string escapes (this is JSON-with-JS-escapes)
try:
    big = big.encode("utf-8").decode("unicode_escape")
except Exception as e:
    print(f"  decode failed: {e}")
print(f"decoded big: {len(big)} chars")

# Count trade markers
print(f"  _txId occurrences: {big.count('_txId')}")

# Strategy: find each trade object by matching balanced braces around _txId
def extract_objects_with(big: str, marker: str) -> list[dict]:
    """Walk through and find each JSON object containing the marker."""
    out = []
    pos = 0
    while True:
        i = big.find(marker, pos)
        if i < 0:
            break
        # Walk backward to find opening {
        depth = 0
        start = i
        while start > 0:
            start -= 1
            ch = big[start]
            if ch == '}':
                depth += 1
            elif ch == '{':
                if depth == 0:
                    break
                depth -= 1
        # Walk forward from start to find matching closing brace
        depth = 0
        end = start
        in_str = False
        esc = False
        while end < len(big):
            ch = big[end]
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = not in_str
            elif not in_str:
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        end += 1
                        break
            end += 1
        chunk = big[start:end]
        try:
            obj = json.loads(chunk)
            out.append(obj)
        except json.JSONDecodeError as e:
            pass
        pos = end + 1
    return out


objs = extract_objects_with(big, '"_txId"')
print(f"\nparsed objects: {len(objs)}")
if objs:
    o = objs[0]
    print("first trade keys:", list(o.keys()))
    print(json.dumps(o, indent=2)[:1500])
