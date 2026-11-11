from datetime import datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

def make_stamp():
    uid4 = uuid4().hex[:4]
    now = datetime.now(ZoneInfo("Australia/Adelaide"))
    return f"{now:%j-%H-%M-%S}-{uid4}"

print(make_stamp()) 