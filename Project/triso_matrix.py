import json
import math
import os

import numpy as np
import openmc
import openmc.deplete
import openmc.model
import openmc.stats


def main():
    ################################################################################
    # User Settings
    ################################################################################
    RUN_INITIAL_CRITICALITY = True
    RUN_DEPLETION = True

    TOTAL_DAYS = 1300
    TARGET_BURNUP = 100  # Need to look up what exactly this is
    POWER_DENSITY = TARGET_BURNUP * 1000 / TOTAL_DAYS

    TIMESTEPS = [1, 4, 5, 10, 30, 50] + [100] * 12
    assert sum(TIMESTEPS) == TOTAL_DAYS, (
        f"timesteps sum to {sum(TIMESTEPS)}, not {TOTAL_DAYS}"
    )

    INITIAL_SETTINGS = {"particles": 100000, "batches": 500, "inactive": 50}
    DEPLETION_SETTINGS = {"particles": 20000, "batches": 100, "inactive": 30}

    ################################################################################
    # Materials
    ################################################################################
    fuel_material = openmc.Material(name="UCO fuel")
    fuel_material.add_nuclide("U235", 0.15667, "ao")
    fuel_material.add_nuclide("U238", 0.84333, "ao")
    fuel_material.add_element("O", 1.5, "ao")
    fuel_material.add_element("C", 0.5, "ao")
    fuel_material.set_density("g/cm3", 10.9)

    porous_carbon_buffer = openmc.Material(name="porous carbon buffer")
    porous_carbon_buffer.add_element("C", 1.0)
    porous_carbon_buffer.set_density("g/cm3", 1.0)
    porous_carbon_buffer.add_s_alpha_beta("c_Graphite")

    inner_pyrolytic_carbon = openmc.Material(name="IPyC")
    inner_pyrolytic_carbon.add_element("C", 1.0)
    inner_pyrolytic_carbon.set_density("g/cm3", 1.9)
    inner_pyrolytic_carbon.add_s_alpha_beta("c_Graphite")

    silicon_carbide = openmc.Material(name="SiC")
    silicon_carbide.add_element("Si", 1.0)
    silicon_carbide.add_element("C", 1.0)
    silicon_carbide.set_density("g/cm3", 3.2)

    outer_pyrolytic_carbon = openmc.Material(name="OPyC")
    outer_pyrolytic_carbon.add_element("C", 1.0)
    outer_pyrolytic_carbon.set_density("g/cm3", 1.9)
    outer_pyrolytic_carbon.add_s_alpha_beta("c_Graphite")

    graphite = openmc.Material(name="graphite matrix")
    graphite.add_element("C", 1.0)
    graphite.set_density("g/cm3", 1.7)
    graphite.add_s_alpha_beta("c_Graphite")

    helium = openmc.Material(name="helium")
    helium.add_element("He", 1.0)
    helium.set_density("g/cm3", 0.003)

    materials = openmc.Materials(
        [
            fuel_material,
            porous_carbon_buffer,
            inner_pyrolytic_carbon,
            silicon_carbide,
            outer_pyrolytic_carbon,
            graphite,
            helium,
        ]
    )

    ################################################################################
    # Single TRISO particle
    ################################################################################

    um = 1e-4  # cm per micrometer

    r0 = 425 / 2 * um  # fuel kernel
    r1 = r0 + 100 * um  # buffer
    r2 = r1 + 40 * um  # IPyC
    r3 = r2 + 35 * um  # SiC
    r4 = r3 + 40 * um  # OPyC (outer radius of the particle, 0.04275 cm)

    s0, s1, s2, s3 = (openmc.Sphere(r=r) for r in (r0, r1, r2, r3))

    triso_cells = [
        openmc.Cell(fill=fuel_material, region=-s0),
        openmc.Cell(fill=porous_carbon_buffer, region=+s0 & -s1),
        openmc.Cell(fill=inner_pyrolytic_carbon, region=+s1 & -s2),
        openmc.Cell(fill=silicon_carbide, region=+s2 & -s3),
        openmc.Cell(fill=outer_pyrolytic_carbon, region=+s3),
    ]
    triso_univ = openmc.Universe(cells=triso_cells)

    ################################################################################
    # Fuel sphere holding 18000 particles
    ################################################################################

    N_PARTICLES = 18000
    target_pf = 0.30

    particle_volume = 4 / 3 * math.pi * r4**3
    sphere_volume = N_PARTICLES * particle_volume / target_pf
    sphere_radius = (3 * sphere_volume / (4 * math.pi)) ** (1 / 3)
    print(f"Fuel sphere radius: {sphere_radius:.3f} cm")

    fuel_sphere = openmc.Sphere(r=sphere_radius)
    sphere_region = -fuel_sphere
    sphere_cell = openmc.Cell(name="fuel sphere", region=sphere_region)

    print("Packing spheres...")
    centers = openmc.model.pack_spheres(
        radius=r4, region=-fuel_sphere, num_spheres=N_PARTICLES, seed=1
    )

    trisos = [openmc.model.TRISO(r4, triso_univ, c) for c in centers]

    bb = sphere_region.bounding_box
    lower_left, upper_right = bb.lower_left, bb.upper_right
    target_pitch = 0.15
    shape = tuple(
        math.ceil((u - l) / target_pitch) for l, u in zip(lower_left, upper_right)
    )
    pitch = (upper_right - lower_left) / shape

    triso_lattice = openmc.model.create_triso_lattice(
        trisos, lower_left, pitch, shape, graphite
    )
    sphere_cell.fill = triso_lattice

    matrix_cell = openmc.Cell(name="helium gap", fill=helium, region=+fuel_sphere)
    unit_univ = openmc.Universe(cells=[sphere_cell, matrix_cell])

    gap = 0.4  # cm
    sphere_pitch = 2 * sphere_radius + gap

    grid = openmc.RectLattice(name="3x3 sphere grid")
    grid.lower_left = (-1.5 * sphere_pitch, -1.5 * sphere_pitch)
    grid.pitch = (sphere_pitch, sphere_pitch)
    grid.universes = [[unit_univ] * 3 for _ in range(3)]

    half = 1.5 * sphere_pitch
    outer_box = openmc.model.RectangularParallelepiped(
        -half,
        half,
        -half,
        half,
        -sphere_pitch / 2,
        sphere_pitch / 2,
        boundary_type="reflective",
    )
    outer_region = -outer_box
    outer_cell = openmc.Cell(name="grid", fill=grid, region=outer_region)

    geom = openmc.Geometry([outer_cell])
    ################################################################################
    # Depletion setup
    ################################################################################
    fuel_material.depletable = True
    fuel_material.volume = 9 * N_PARTICLES * (4 / 3) * np.pi * r0**3
    print(f"Total kernal volume: {fuel_material.volume:.2f} cm3")
    print(f"Heavy-metal mass: {fuel_material.fissionable_mass:.2f} g")
    print(
        f"Total power at {POWER_DENSITY:.2f} W/gHM: "
        f"{POWER_DENSITY * fuel_material.fissionable_mass:.1f} W"
    )

    ################################################################################
    # Settings
    ################################################################################
    box_bb = outer_region.bounding_box

    def make_settings(particles, batches, inactive):
        settings = openmc.Settings()
        settings.run_mode = "eigenvalue"
        settings.particles = particles
        settings.batches = batches
        settings.inactive = inactive
        settings.source = openmc.IndependentSource(
            space=openmc.stats.Box(box_bb.lower_left, box_bb.upper_right),
            constraints={"fissionable": True},
        )
        settings.source_rejection_fraction = 0.001

        entropy_mesh = openmc.RegularMesh()
        entropy_mesh.lower_left = box_bb.lower_left
        entropy_mesh.upper_right = box_bb.upper_right
        entropy_mesh.dimension = (9, 9, 3)
        settings.entropy_mesh = entropy_mesh
        return settings

    ################################################################################
    # Plots
    ################################################################################
    width = 3 * sphere_pitch + 0.2
    depth = sphere_pitch + 0.2

    plot_xy = openmc.SlicePlot()
    plot_xy.basis = "xy"
    plot_xy.origin = (0, 0, 0)
    plot_xy.width = (width, width)
    plot_xy.pixels = (1000, 1000)
    plot_xy.color_by = "material"

    plot_xz = openmc.SlicePlot()
    plot_xz.basis = "xz"
    plot_xz.origin = (0, 0, 0)
    plot_xz.width = (width, depth)
    plot_xz.pixels = (1000, int(1000 * depth / width))
    plot_xz.color_by = "material"

    plots = openmc.Plots([plot_xy, plot_xz])

    model = openmc.Model(
        geometry=geom,
        materials=materials,
        settings=make_settings(**INITIAL_SETTINGS),
        plots=plots,
    )
    model.export_to_model_xml("model.xml")
    os.makedirs("plots", exist_ok=True)
    model.plot_geometry(cwd="plots")

    if RUN_INITIAL_CRITICALITY:
        os.makedirs("initial_run", exist_ok=True)
        sp_path = model.run(cwd="initial_run")
        with openmc.StatePoint(sp_path) as sp:
            keff = sp.keff
            assert keff is not None
            print(f"k-eff = {keff.n:.5f} +/- {keff.s:.5f}")
            with open("keff.json", "w") as f:
                json.dump({"keff": keff.n, "keff_std": keff.s}, f)

            k_gen = sp.k_generation
            assert k_gen is not None
            np.savetxt("keff_per_batch.csv", np.asarray(k_gen), header="k per batch")

    if RUN_DEPLETION:
        model.settings = make_settings(**DEPLETION_SETTINGS)

        model.deplete(
            timesteps=TIMESTEPS,
            method="cecm",
            power_density=POWER_DENSITY,
            timestep_units="d",
            directory="depletion",
        )

        results = openmc.deplete.Results("depletion/depletion_results.h5")
        t_days, k = results.get_keff(time_units="d")
        burnup = POWER_DENSITY * t_days / 1000

        np.savetxt(
            "keff_vs_burnup.csv",
            np.column_stack([t_days, burnup, k[:, 0], k[:, 1]]),
            delimiter=",",
            header="days,MWd_per_kgHM,keff,keff_std",
            comments="",
        )


if __name__ == "__main__":
    main()
