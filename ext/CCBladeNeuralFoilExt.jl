#=
NeuralFoil airfoils for CCBlade.  Loaded when both CCBlade and NeuralFoil are loaded.

The post-stall model follows AeroSandbox (Airfoil.get_aero_from_neuralfoil with include_360_deg_effects),
which NeuralFoil's author uses with it: NeuralFoil's coefficients are blended into those of
Truong, V. K., "An analytical model for airfoil aerodynamic characteristics over the entire 360 deg angle of
attack range," J. Renewable Sustainable Energy, 12, 033303, 2020. doi:10.1063/1.5126055
=#

module CCBladeNeuralFoilExt

using CCBlade: CCBlade, NeuralFoilAF
using NeuralFoil: NeuralFoil, NetParameters, KulfanParameters, get_aero_from_kulfan_parameters


# ------ constructors -------

function CCBlade.NeuralFoilAF(kulfan_parameters::KulfanParameters;
        model_size="xlarge",
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        scale=1.0,
        alpha_offset=0.0,
        post_stall=true,
        net_cache=nothing,
    )

    # NeuralFoil is only trained for 8 weights per side
    if length(kulfan_parameters.upper_weights) != 8 || length(kulfan_parameters.lower_weights) != 8
        error("NeuralFoil takes exactly 8 Kulfan weights per side")
    end

    if isnothing(net_cache)
        net_cache = NetParameters(; model_size=model_size)
    end

    # promote to the same type, e.g., duals
    TF = promote_type(
        typeof(n_crit),
        typeof(xtr_upper),
        typeof(xtr_lower),
        typeof(scale),
        typeof(alpha_offset),
    )

    return NeuralFoilAF(
        kulfan_parameters,
        net_cache,
        TF(n_crit),
        TF(xtr_upper),
        TF(xtr_lower),
        TF(scale),
        TF(alpha_offset),
        post_stall,
    )
end

function CCBlade.NeuralFoilAF(upper_weights, lower_weights, leading_edge_weight, TE_thickness; kwargs...)
    kulfan_parameters = KulfanParameters(upper_weights, lower_weights, leading_edge_weight, TE_thickness)
    return NeuralFoilAF(kulfan_parameters; kwargs...)
end

function CCBlade.NeuralFoilAF(coordinates::AbstractMatrix; kwargs...)
    warn_unless_normalized(coordinates)

    # the fit normalizes the coordinates it is given in place
    kulfan_parameters = NeuralFoil.get_kulfan_parameters(copy(coordinates))
    return NeuralFoilAF(kulfan_parameters; kwargs...)
end


"""
(private) Warn unless the coordinates are normalized as NeuralFoil's fit takes them: an odd number of points, the
middle one the leading edge at (0, 0), and the trailing edge, midway between the first and last points, at (1, 0).
The fit only shifts and scales x to [0, 1], so it fits a turned or offset airfoil as another airfoil, and it does
not keep the scale.  The tolerance is 0.06 deg in angle and 0.1% in chord; points ahead of the leading edge, as in
cambered NACA sections, are fine.
"""
function warn_unless_normalized(coordinates; tol=1e-3)

    n = size(coordinates, 1)
    xle = coordinates[div(n + 1, 2), 1]
    yle = coordinates[div(n + 1, 2), 2]
    xte = (coordinates[1, 1] + coordinates[n, 1])/2
    yte = (coordinates[1, 2] + coordinates[n, 2])/2

    if iseven(n) || max(abs(xle), abs(yle), abs(xte - 1), abs(yte)) > tol
        @warn "NeuralFoil's fit takes normalized coordinates: an odd number of points, the middle one (the leading " *
            "edge) at (0, 0), and the trailing edge (midway between the first and last points) at (1, 0).  " *
            "These have $n points, the middle one at ($xle, $yle), and the trailing edge at ($xte, $yte), " *
            "so the fit, or the chord NeuralFoil's coefficients refer to, will be wrong.  Normalize or resample " *
            "the airfoil, or fit its Kulfan parameters elsewhere and give the turn and scale that normalized it " *
            "with alpha_offset and scale."
    end

    return nothing
end


# ------ evaluation -------

function CCBlade.afeval(af::NeuralFoilAF, alpha, Re, Mach)

    # the angle of attack and Reynolds number of the normalized airfoil, whose chord is 1/scale of the section's
    alpha += af.alpha_offset
    Re /= af.scale

    # NeuralFoil takes degrees, and is incompressible
    alpha_deg = alpha*180/pi
    outputs = get_aero_from_kulfan_parameters(af.kulfan, alpha_deg, Re; n_crit=af.n_crit,
        xtr_upper=af.xtr_upper, xtr_lower=af.xtr_lower, net_cache=af.net)
    cl = outputs.cl[1]
    cd = outputs.cd[1]

    if af.post_stall
        cl, cd = post_stall_blend(cl, cd, alpha_deg, Re)
    end

    # forces per span are the same: refer the coefficients to the section's chord
    cl /= af.scale
    cd /= af.scale

    return cl, cd
end


"""
(private) Lift and drag coefficients of a fully separated airfoil from Truong (2020), with the
coefficients Truong gives for the NACA 0012.  alpha in degrees.
"""
function post_stall_coefficients(alpha_deg)

    sa = sind(alpha_deg)
    ca = cosd(alpha_deg)

    # normal force
    cd90 = 2.08 + 8.36e-2*ca + 4.06e-1*ca^2
    cn = cd90*sa

    # tangential force
    ct = (9.00e-2 - 1.78e-1*ca - 2.98e-1*ca^3)*sa^2

    # rotate to wind axes
    cl = cn*ca + ct*sa
    cd = cn*sa - ct*ca

    return cl, cd
end


"""
(private) Blend NeuralFoil's coefficients into the post-stall model past +/- 20 degrees, as AeroSandbox does.
alpha in degrees.
"""
function post_stall_blend(cl, cd, alpha_deg, Re)

    # the blend is not periodic in alpha: take it in [-180, 180)
    absalpha = abs(mod(alpha_deg + 180, 360) - 180)

    # a smooth max of (alpha - 20, -20 - alpha) in degrees, -20 + log(2 cosh(alpha)), written to not overflow
    separated = (-20 + absalpha + log1p(exp(-2*absalpha))) / 3

    # weight of the separated flow: 0.5 at 20 degrees, 0.12 at 17, 0.88 at 23
    w = (tanh(separated) + 1)/2

    cl_sep, cd_sep = post_stall_coefficients(alpha_deg)

    # turbulent flat plate skin friction keeps the separated drag positive at 0 and 180 degrees
    cf = 0.074/abs(Re)^0.2

    cl = w*cl_sep + (1 - w)*cl
    cd = exp(w*log(cd_sep + cf) + (1 - w)*log(cd))  # blended in log space

    return cl, cd
end

end  # module
