import matplotlib.pyplot as plt
import openmc
import openmc.stats
from matplotlib.patches import Patch

RHO = 18.794


def build_model(S):
    mat = []

    fuel = openmc.Material(name="fuel")
    fuel.add_nuclide("U235", 0.9767, "wo")
    fuel.add_nuclide("U238", 0.0233, "wo")
    fuel.set_density("g/cm3", RHO)
    mat.append(fuel)

    water = openmc.Material(name="Water")
    water.add_element("H", 2.0)
    water.add_element("O", 1.0)
    water.set_density("g/cm3", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")
    mat.append(water)

    cell = []

    xmin = openmc.XPlane(-S / 2)
    xmax = openmc.XPlane(S / 2)
    ymin = openmc.YPlane(-S / 2)
    ymax = openmc.YPlane(S / 2)
    zmin = openmc.ZPlane(-S / 2)
    zmax = openmc.ZPlane(S / 2)
    core = +xmin & -xmax & +ymin & -ymax & +zmin & -zmax
    cell.append(openmc.Cell(name="core", fill=fuel, region=core))

    xminw = openmc.XPlane(-S / 2 - 40, boundary_type="vacuum")
    xmaxw = openmc.XPlane(S / 2 + 40, boundary_type="vacuum")
    yminw = openmc.YPlane(-S / 2 - 40, boundary_type="vacuum")
    ymaxw = openmc.YPlane(S / 2 + 40, boundary_type="vacuum")
    zminw = openmc.ZPlane(-S / 2 - 40, boundary_type="vacuum")
    zmaxw = openmc.ZPlane(S / 2 + 40, boundary_type="vacuum")
    refl = +xminw & -xmaxw & +yminw & -ymaxw & +zminw & -zmaxw & ~core
    cell.append(openmc.Cell(name="water", fill=water, region=refl))

    settings = openmc.Settings()
    settings.batches = 150
    settings.inactive = 50
    settings.particles = 20000
    settings.source = openmc.IndependentSource(space=openmc.stats.Point((0, 0, 0)))

    return openmc.Model(openmc.Geometry(cell), openmc.Materials(mat), settings)


S_crit, guesses, keffs = openmc.search_for_keff(
    build_model,
    bracket=[3.0, 25.0],
    tol=1e-4,
    print_iterations=True,
    run_args={"output": False},
)

V = S_crit**3
print(f"R = {S_crit:.3f} cm")
print(f"Volume = {V:.1f} cm3, mass = {RHO * V / 1000:.2f} kg")

model = build_model(S_crit)
(fuel, water) = model.materials
model.settings.batches = 500
model.settings.inactive = 50
sp_path = model.run(output=False)

L = 2.4 * S_crit

fig, ax = plt.subplots(figsize=(7, 7))
model.geometry.root_universe.plot(
    basis="xz",
    origin=(0, 0, 0),
    width=(L, L),
    pixels=(800, 800),
    color_by="material",
    colors={fuel: "firebrick", water: "steelblue"},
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
            label="U (97.67 wt% U-235)",
        ),
        Patch(facecolor="steelblue", linewidth=0.5, label="Water"),
    ],
    loc="upper right",
    frameon=False,
    framealpha=0.9,
    fontsize=9,
)
fig.savefig("problem15.png", dpi=200, bbox_inches="tight")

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
