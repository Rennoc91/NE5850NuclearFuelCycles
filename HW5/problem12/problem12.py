import matplotlib.pyplot as plt
import numpy as np
import openmc
import openmc.stats
from matplotlib.patches import Patch

### Materials
sol = openmc.Material(name="UO2F2 Solution")
sol.add_nuclide("U235", 0.0021354)
sol.add_nuclide("U238", 0.00015382)
sol.add_nuclide("O16", 0.33383)
sol.add_nuclide("H1", 0.65930)
sol.add_nuclide("F19", 0.0045756)
sol.add_s_alpha_beta("c_H_in_H2O")
sol.set_density("g/cm3", 1.131)

alum = openmc.Material(name="Aluminum")
alum.add_element("Al", 1.0)
alum.set_density("g/cm3", 2.71)

materials = openmc.Materials([sol, alum])

### Geometry
r_in = 10.15  # cm
thick = 0.15  # cm
height = 41.4  # cm
gap = 0.38  # cm
r_out = r_in + thick
spacing = 2 * r_out + gap

centers = [(0, 0), (spacing, 0), (spacing / 2, spacing * np.sqrt(3) / 2)]

z0 = openmc.ZPlane(z0=0.0, boundary_type="vacuum")
zb = openmc.ZPlane(z0=thick)
zh = openmc.ZPlane(z0=thick + height)
zt = openmc.ZPlane(z0=2 * thick + height, boundary_type="vacuum")

xmin = openmc.XPlane(x0=-40, boundary_type="vacuum")
xmax = openmc.XPlane(x0=spacing + 40, boundary_type="vacuum")
ymin = openmc.YPlane(y0=-40, boundary_type="vacuum")
ymax = openmc.YPlane(y0=spacing + 40, boundary_type="vacuum")
box = +xmin & -xmax & +ymin & -ymax & +z0 & -zt

cells, columns = [], []
for x, y in centers:
    c_in = openmc.ZCylinder(x0=x, y0=y, r=r_in)
    c_out = openmc.ZCylinder(x0=x, y0=y, r=r_out)

    cells.append(openmc.Cell(fill=sol, region=-c_in & +zb & -zh))
    cells.append(
        openmc.Cell(fill=alum, region=-c_out & +z0 & -zb)
    )  # Bottom of the Cylinder
    cells.append(
        openmc.Cell(fill=alum, region=-c_out & +zh & -zt)
    )  # Top of the cylinder
    cells.append(openmc.Cell(fill=alum, region=+c_in & -c_out & +zb & -zh))
    columns.append(-c_out & +z0 & -zt)

outside = box & ~columns[0] & ~columns[1] & ~columns[2]
cells.append(openmc.Cell(fill=None, region=outside))

geometry = openmc.Geometry(cells)

settings = openmc.Settings()
settings.batches = 500
settings.inactive = 50
settings.particles = 20000
settings.source = openmc.IndependentSource(
    space=openmc.stats.Box(
        (-12, -12, thick),
        (spacing + 12, spacing + 12, thick + height),
    ),
    constraints={"fissionable": True},
)

y_top = spacing * np.sqrt(3) / 2
origin = (spacing / 2, y_top / 2, height / 2)
x_span = spacing + 2 * r_out + 4

model = openmc.Model(geometry, materials, settings)
model.export_to_xml()
(fuel, aluminum) = model.materials
fig, ax = plt.subplots(figsize=(7, 7))
model.geometry.root_universe.plot(
    basis="xy",
    origin=(origin),
    width=(x_span, x_span),
    pixels=(800, 800),
    color_by="material",
    colors={fuel: "firebrick", aluminum: "steelblue"},
    legend=False,
    axes=ax,
)
ax.set_xlabel("x (cm)")
ax.set_ylabel("y (cm)")
ax.legend(
    handles=[
        Patch(
            facecolor="firebrick",
            linewidth=0.5,
            label="U(93.2)O2F2",
        ),
        Patch(facecolor="steelblue", linewidth=0.5, label="Aluminum"),
    ],
    loc="upper right",
    frameon=False,
    framealpha=0.9,
    fontsize=9,
)
fig.savefig("prob12_assembly.png", dpi=200, bbox_inches="tight")
openmc.run()

with openmc.StatePoint(f"statepoint.{settings.batches}.h5") as sp:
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
