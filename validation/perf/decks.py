from pathlib import Path

def deck(name, lines):
    Path(name + ".cir").write_bytes(("\n".join(lines + [".end"]) + "\n").encode("ascii"))

for n in (20, 40, 60):
    a = [f"Grid {n}", "V1 g0_0 0 1"]
    k = 0
    for i in range(n):
        for j in range(n):
            for x, y in ((i+1, j), (i, j+1)):
                if x < n and y < n:
                    a.append(f"R{k} g{i}_{j} g{x}_{y} 1")
                    k += 1
    last = f"g{n-1}_{n-1}"
    deck(f"grid{n}", a + [f"Rl {last} 0 1", f".save v({last})", ".op"])

for n in (100, 500, 1000, 2000, 4000, 8000):
    a = [f"RC ladder {n}", "V1 n0 0 PULSE(0 1 0 1n 1n 5u 10u) AC 1"]
    for i in range(1, n+1):
        a += [f"R{i} n{i-1} n{i} 100", f"C{i} n{i} 0 10p"]
    for k, cmd in (("ac", ".ac dec 50 1k 100meg"), ("tran", ".tran 10n 20u")):
        deck(f"rc{n}_{k}", a + [f".save v(n{n})", cmd])

deck("rect", ["Full bridge", "V1 a b SIN(0 12 50)",
    ".model d d(is=1e-9 rs=0.05 n=1.5 cjo=50p tt=1u)", "D1 a p d",
    "D2 b p d", "D3 0 a d", "D4 0 b d", "C1 p 0 470u", "R1 p 0 100",
    ".save v(p)", ".tran 10u 200m"])

for n in (11, 51, 201):
    a = [f"Ring {n}",
        ".model nm nmos level=1 vto=0.7 kp=100u lambda=0.02 cgso=0.3n cgdo=0.3n cbd=5f cbs=5f",
        ".model pm pmos level=1 vto=-0.7 kp=40u lambda=0.02 cgso=0.3n cgdo=0.3n cbd=5f cbs=5f",
        "Vdd vdd 0 3.3"]
    for i in range(n):
        j = (i+1) % n
        a += [f"MN{i} s{j} s{i} 0 0 nm w=2u l=0.5u",
              f"MP{i} s{j} s{i} vdd vdd pm w=5u l=0.5u", f"C{i} s{i} 0 20f"]
    deck(f"ring{n}", a + [".ic v(s0)=0 v(s1)=3.3", ".save v(s0)", ".tran 20p 100n"])
