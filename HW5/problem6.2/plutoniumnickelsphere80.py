import matplotlib.pyplot as plt
import numpy as np
import openmc
import openmc.stats
from matplotlib.patches import Patch

RHO = 19.81  # g/cm3


def build_model(R):
    fuel = openmc.Material(name="fuel")
    fuel.add_nuclide("Pu239", 0.80, "wo")
    fuel.add_nuclide("Pu238", 0.20, "wo")
    fuel.set_density("g/cm3", RHO)

    nickel = openmc.Material(name="nickel")
    nickel.add_element("Ni", 1.0)
    nickel.set_density("g/cm3", 8.908)

    R_reflect = R + 0.10
    core = openmc.Sphere(r=R)
    reflector = openmc.Sphere(r=R_reflect, boundary_type="vacuum")
    cell = openmc.Cell(fill=fuel, region=-core)
    cell1 = openmc.Cell(fill=nickel, region=+core & -reflector)

    settings = openmc.Settings()
    settings.batches = 150
    settings.inactive = 50
    settings.particles = 20000
    settings.source = openmc.IndependentSource(space=openmc.stats.Point((0, 0, 0)))

    return openmc.Model(
        openmc.Geometry([cell, cell1]), openmc.Materials([fuel, nickel]), settings
    )


R_crit, guesses, keffs = openmc.search_for_keff(
    build_model,
    bracket=[2.0, 5.0],
    tol=1e-4,
    print_iterations=True,
    run_args={"output": False},
)

V = 4 / 3 * np.pi * R_crit**3
print(f"R = {R_crit:.3f} cm, mass = {RHO * V / 1000:.2f} kg")
model = build_model(R_crit)
(fuel, nickel) = model.materials
model.settings.batches = 500
model.settings.inactive = 50
model.settings.particles = 50000
sp_path = model.run(output=False)

L = 2 * R_crit * 1.2

fig, ax = plt.subplots(figsize=(7, 7))
model.geometry.root_universe.plot(
    basis="xz",
    origin=(0, 0, 0),
    width=(L, L),
    pixels=(800, 800),
    color_by="material",
    colors={fuel: "firebrick", nickel: "steelblue"},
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
            label="Pu (95.5 wt% Pu-239)",
        ),
        Patch(facecolor="steelblue", linewidth=0.5, label="Nickel"),
    ],
    loc="upper right",
    frameon=False,
    framealpha=0.9,
    fontsize=9,
)
fig.savefig("pu_nickel_sphere_geometry.png", dpi=200, bbox_inches="tight")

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
