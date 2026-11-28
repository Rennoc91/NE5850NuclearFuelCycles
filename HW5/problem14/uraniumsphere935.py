import numpy as np
import openmc
import openmc.stats

RHO = 18.8


def build_model(R):
    mat = []

    fuel = openmc.Material(name="fuel")
    fuel.add_nuclide("U235", 0.109, "wo")
    fuel.add_nuclide("U238", 0.891, "wo")
    fuel.set_density("g/cm3", RHO)
    mat.append(fuel)

    graphite = openmc.Material(name="Graphite")
    graphite.add_element("C", 1.0)
    graphite.set_density("g/cm3", 1.70)
    graphite.add_s_alpha_beta("c_Graphite")
    mat.append(graphite)

    cell = []

    s1 = openmc.Sphere(r=R)
    s2 = openmc.Sphere(r=R + 50, boundary_type="vacuum")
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
    tol=1e-3,
    print_iterations=True,
    run_args={"output": False},
)

V = np.pi * R_crit**2 * 4 / 3
print(f"R = {R_crit:.3f} cm")
print(f"Volume = {V:.1f} cm3, mass = {RHO * V / 1000:.2f} kg")
