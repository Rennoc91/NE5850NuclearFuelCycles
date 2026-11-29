import openmc
import openmc.stats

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
    tol=1e-3,
    print_iterations=True,
    run_args={"output": False},
)

V = S_crit**3
print(f"R = {S_crit:.3f} cm")
print(f"Volume = {V:.1f} cm3, mass = {RHO * V / 1000:.2f} kg")
