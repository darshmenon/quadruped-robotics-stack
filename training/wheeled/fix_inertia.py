import sys, re
import xml.etree.ElementTree as ET
p = sys.argv[1]; t = ET.parse(p); n = 0
for i in t.getroot().iter("inertial"):
    ine = i.find("inertia"); mass = i.find("mass")
    if ine is None: continue
    m = max(float(mass.get("value", "0.01")), 0.01); mass.set("value", str(m))
    d = [max(float(ine.get(k, 0)), 1e-5) for k in ("ixx", "iyy", "izz")]
    for k, v in zip(("ixx", "iyy", "izz"), d): ine.set(k, str(v))
    for k in ("ixy", "ixz", "iyz"): ine.set(k, "0")
    n += 1
t.write(p); print("fixed", n)
