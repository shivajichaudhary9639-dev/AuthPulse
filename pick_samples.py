import zipfile, random, os, sys

z = zipfile.ZipFile(sys.argv[1])
names = [n.replace("\\", "/") for n in z.namelist()]
for kind in ("fake", "real"):
    pool = [n for n in names
            if ("/test/" in n or "/valid/" in n)
            and ("/" + kind + "/") in n
            and n.lower().endswith((".jpg", ".jpeg", ".png"))]
    if not pool:
        print(kind, "nahi mila. Zip ke pehle naam:", names[:8])
        continue
    random.shuffle(pool)
    os.makedirs("samples_" + kind, exist_ok=True)
    for i, n in enumerate(pool[:10]):
        with open("samples_%s/%s%d.jpg" % (kind, kind, i), "wb") as f:
            f.write(z.read(n))
    print(kind, "mile:", len(pool), "-> 10 save kiye")