import math

import openmc

RATIO = 1.74  # H/R for H/D = 0.87
RHO = 19.84  # g/cm3, replace with your material's density


def build_model(R):
    H = RATIO * R

    fuel = openmc.Material(name="fuel")
    fuel.add_nuclide("Pu239", 1, "wo")  # replace with your material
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
    bracket=[3.0, 5.0],  # cm, should straddle k = 1
    tol=1e-3,
    print_iterations=True,
    run_args={"output": False},
)

H_crit = RATIO * R_crit
V = math.pi * R_crit**2 * H_crit
print(f"R = {R_crit:.3f} cm, H = {H_crit:.3f} cm")
print(f"Volume = {V:.1f} cm3, mass = {RHO * V / 1000:.2f} kg")
