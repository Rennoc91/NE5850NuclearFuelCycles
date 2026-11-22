import math

import openmc
import openmc.stats

core_rho = 18.42  # g/cm^3
thick = 5.0  # cm of reflector

## Materials
core = openmc.Material(name="core")
core.add_nuclide("U233", 1, "wo")
core.set_density("g/cm3", core_rho)

water = openmc.Material(name="water")
water.add_element("H", 2.0)
water.add_element("O", 1.0)
water.set_density("g/cm3", 1.0)
water.add_s_alpha_beta("c_H_in_H2O")

lead = openmc.Material(name="lead")
lead.add_element("Pb", 1.0)
lead.set_density("g/cm3", 11.35)

graphite = openmc.Material(name="graphite")
graphite.add_element("C", 1.0)
graphite.set_density("g/cm3", 1.70)
graphite.add_s_alpha_beta("c_Graphite")

mgo = openmc.Material(name="magnesium oxide")
mgo.add_element("Mg", 1.0)
mgo.add_element("O", 1.0)
mgo.set_density("g/cm3", 3.58)

du = openmc.Material(name="depleted uranium")  # depleted uranium
du.add_nuclide("U238", 0.988, "wo")
du.add_nuclide("U235", 0.002, "wo")
du.set_density("g/cm3", 18.9)

reflectors = [water, lead, graphite, mgo, du]


def build_model(R, reflect, t):
    s1 = openmc.Sphere(r=R)
    s2 = openmc.Sphere(r=R + t, boundary_type="vacuum")
    cells = [
        openmc.Cell(fill=core, region=-s1),
        openmc.Cell(fill=reflect, region=+s1 & -s2),
    ]
    materials = [core, reflect]

    settings = openmc.Settings()
    settings.batches = 150
    settings.inactive = 50
    settings.particles = 20000
    settings.source = openmc.IndependentSource(space=openmc.stats.Point((0, 0, 0)))

    return openmc.Model(openmc.Geometry(cells), openmc.Materials(materials), settings)


for refl in reflectors:
    print(f"==={refl.name}===")
    R_crit, guesses, keffs = openmc.search_for_keff(
        build_model,
        bracket=[2.0, 15.0],
        model_args={"reflect": refl, "t": thick},
        tol=1e-3,
        print_iterations=True,
        run_args={"output": False, "cwd": f"runs/{refl.name}"},
    )
    V = 4 / 3 * math.pi * R_crit**3
    print(f"R = {R_crit:.3f} cm, mass = {core_rho * V / 1000:.2f} kg")
