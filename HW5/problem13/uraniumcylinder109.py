import numpy as np
import openmc
import openmc.stats

RATIO = 1.74
RHO = 18.63


def build_model(R):
    H = RATIO * R

    fuel = openmc.Material(name="fuel")
    fuel.add_nuclide("U235", 0.109, "wo")
    fuel.add_nuclide("U238", 0.891, "wo")
    fuel.set_density("g/cm3", RHO)

    water = openmc.Material(name="Water")
    water.add_element("H", 2.0)
    water.add_element("O", 1.0)
    water.set_density("g/cm3", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")

    mat = [fuel, water]
    cell = []

    cyl = openmc.ZCylinder(r=R)
    top = openmc.ZPlane(z0=H / 2)
    bot = openmc.ZPlane(z0=-H / 2)
    cell.append(openmc.Cell(fill=fuel, region=-cyl & -top & +bot))

    cylw = openmc.ZCylinder(r=R + 40, boundary_type="vacuum")
    topw = openmc.ZPlane(z0=H / 2 + 40, boundary_type="vacuum")
    botw = openmc.ZPlane(z0=-H / 2 - 40, boundary_type="vacuum")
    cell.append(
        openmc.Cell(fill=water, region=~(-cyl & -top & +bot) & -cylw & -topw & +botw)
    )

    settings = openmc.Settings()
    settings.batches = 150
    settings.inactive = 50
    settings.particles = 20000
    settings.source = openmc.IndependentSource(space=openmc.stats.Point((0, 0, 0)))

    return openmc.Model(openmc.Geometry(cell), openmc.Materials(mat), settings)


R_crit, guesses, keffs = openmc.search_for_keff(
    build_model,
    bracket=[7.0, 25.0],
    tol=1e-3,
    print_iterations=True,
    run_args={"output": False},
)

H_crit = RATIO * R_crit
V = np.pi * R_crit**2 * H_crit
print(f"R = {R_crit:.3f} cm, H = {H_crit:.3f} cm")
print(f"Volume = {V:.1f} cm3, mass = {RHO * V / 1000:.2f} kg")
