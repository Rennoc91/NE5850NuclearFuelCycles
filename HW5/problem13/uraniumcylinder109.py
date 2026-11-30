import matplotlib.pyplot as plt
import numpy as np
import openmc
import openmc.stats
from matplotlib.patches import Patch

RATIO = 1.847
RHO = 18.63


def build_model(R):
    H = RATIO * R

    fuel = openmc.Material(name="fuel")
    fuel.add_nuclide("U235", 0.109, "wo")
    fuel.add_nuclide("U238", 0.891, "wo")
    fuel.set_density("g/cm3", RHO)

    cyl = openmc.ZCylinder(r=R, boundary_type="vacuum")
    top = openmc.ZPlane(z0=H / 2, boundary_type="vacuum")
    bot = openmc.ZPlane(z0=-H / 2, boundary_type="vacuum")
    cell = openmc.Cell(fill=fuel, region=-cyl & -top & +bot)

    settings = openmc.Settings()
    settings.batches = 150
    settings.inactive = 50
    settings.particles = 20000
    settings.source = openmc.IndependentSource(space=openmc.stats.Point((0, 0, 0)))

    return openmc.Model(openmc.Geometry([cell]), openmc.Materials([fuel]), settings)


R_crit, guesses, keffs = openmc.search_for_keff(
    build_model,
    bracket=[3.0, 45.0],
    tol=1e-4,
    print_iterations=True,
    run_args={"output": False},
)

H_crit = RATIO * R_crit
V = np.pi * R_crit**2 * H_crit
print(f"R = {R_crit:.3f} cm, H = {H_crit:.3f} cm")
print(f"Volume = {V:.1f} cm3, mass = {RHO * V / 1000:.2f} kg")

model = build_model(R_crit)
(fuel,) = model.materials
model.settings.batches = 500
model.settings.inactive = 50
model.settings.particles = 50000
sp_path = model.run(output=False)


fig, ax = plt.subplots(figsize=(7, 7))
model.geometry.root_universe.plot(
    basis="xz",
    origin=(0, 0, 0),
    width=(H_crit + 5, H_crit + 5),
    pixels=(800, 800),
    color_by="material",
    colors={fuel: "firebrick"},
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
            label="U (10.9 wt% U-235)",
        ),
    ],
    loc="upper right",
    frameon=False,
    framealpha=0.9,
    fontsize=9,
)
fig.savefig("problem13.png", dpi=200, bbox_inches="tight")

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
