import matplotlib.pyplot as plt
import numpy as np
import openmc
import openmc.stats
from matplotlib.patches import Patch

RHO = 18.8


def build_model(R):
    mat = []

    fuel = openmc.Material(name="fuel")
    fuel.add_nuclide("U235", 0.935, "wo")
    fuel.add_nuclide("U238", 0.065, "wo")
    fuel.set_density("g/cm3", RHO)
    mat.append(fuel)

    graphite = openmc.Material(name="Graphite")
    graphite.add_element("C", 1.0)
    graphite.set_density("g/cm3", 1.70)
    graphite.add_s_alpha_beta("c_Graphite")
    mat.append(graphite)

    cell = []

    s1 = openmc.Sphere(r=R)
    s2 = openmc.Sphere(r=R + 100, boundary_type="vacuum")
    cell.append(openmc.Cell(fill=fuel, region=-s1))
    cell.append(openmc.Cell(fill=graphite, region=+s1 & -s2))

    settings = openmc.Settings()
    settings.batches = 150
    settings.inactive = 50
    settings.particles = 20000
    settings.source = openmc.IndependentSource(space=openmc.stats.Point((0, 0, 0)))

    return openmc.Model(openmc.Geometry(cell), openmc.Materials(mat), settings)


R_crit, guesses, keffs = openmc.search_for_keff(
    build_model,
    bracket=[3.0, 25.0],
    tol=1e-4,
    print_iterations=True,
    run_args={"output": False},
)

V = np.pi * R_crit**2 * 4 / 3
print(f"R = {R_crit:.3f} cm")
print(f"Volume = {V:.1f} cm3, mass = {RHO * V / 1000:.2f} kg")

model = build_model(R_crit)
(fuel, graphite) = model.materials
model.settings.batches = 500
model.settings.inactive = 50
sp_path = model.run(output=False)

L = 2 * R_crit * 1.2

fig, ax = plt.subplots(figsize=(7, 7))
model.geometry.root_universe.plot(
    basis="xz",
    origin=(0, 0, 0),
    width=(L, L),
    pixels=(800, 800),
    color_by="material",
    colors={fuel: "firebrick", graphite: "steelblue"},
    legend=False,
    axes=ax,
)
ax.set_xlabel("x (cm)")
ax.set_ylabel("z (cm)")
ax.legend(
    handles=[
        Patch(
            facecolor="firebrick",
            linewidth=0.5,
            label="U (93.5 wt% U-235)",
        ),
        Patch(facecolor="steelblue", linewidth=0.5, label="Graphite"),
    ],
    loc="upper right",
    frameon=False,
    framealpha=0.9,
    fontsize=9,
)
fig.savefig("problem14.png", dpi=200, bbox_inches="tight")

with openmc.StatePoint(sp_path) as sp:
    k = sp.keff
    gt = sp.global_tallies
    leak_row = gt[gt["name"] == b"leakage"][0]
    leakage_mean = leak_row["mean"]
    leakage_std = leak_row["std_dev"]

print(f"keff = {k.n:.5f}")
print(f"95% confidence interval = +-  {k.s * 1.96}")
upper_bound = k.n + 1.96 * k.s
lower_bound = k.n - 1.96 * k.s
print(f"Upper Bound = {upper_bound:.5f}")
print(f"Lower Bound = {lower_bound:.5f}")
print(f"Mean leakage = {leakage_mean:.5f}")
print(f"Leakage std dev = {leakage_std:.5f}")
