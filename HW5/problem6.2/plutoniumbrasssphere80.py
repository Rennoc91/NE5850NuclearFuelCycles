import math

import openmc
import openmc.stats

RHO = 19.8  # g/cm3


def build_model(R):
    fuel = openmc.Material(name="fuel")
    fuel.add_nuclide("Pu239", 0.80, "wo")
    fuel.add_nuclide("Pu238", 0.20, "wo")
    fuel.set_density("g/cm3", RHO)

    brass = openmc.Material(name="brass")
    brass.add_element("Cu", 0.70, "wo")
    brass.add_element("Zn", 0.30, "wo")
    brass.set_density("g/cm3", 8.53)

    R_reflect = R + 0.10
    core = openmc.Sphere(r=R)
    reflector = openmc.Sphere(r=R_reflect, boundary_type="vacuum")
    cell = openmc.Cell(fill=fuel, region=-core)
    cell1 = openmc.Cell(fill=brass, region=+core & -reflector)

    sphere = openmc.Sphere(r=R, boundary_type="vacuum")
    cell = openmc.Cell(fill=fuel, region=-sphere)

    settings = openmc.Settings()
    settings.batches = 150
    settings.inactive = 50
    settings.particles = 20000
    settings.source = openmc.IndependentSource(space=openmc.stats.Point((0, 0, 0)))

    return openmc.Model(
        openmc.Geometry([cell, cell1]), openmc.Materials([fuel, brass]), settings
    )


R_crit, guesses, keffs = openmc.search_for_keff(
    build_model,
    bracket=[2.0, 5.0],
    tol=1e-3,
    print_iterations=True,
    run_args={"output": False},
)

V = 4 / 3 * math.pi * R_crit**3
print(f"R = {R_crit:.3f} cm, mass = {RHO * V / 1000:.2f} kg")
