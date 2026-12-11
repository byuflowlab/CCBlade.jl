#=
NeuralFoil airfoils for CCBlade.  Loaded when both CCBlade and NeuralFoil are loaded.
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

    # forces per span are the same: refer the coefficients to the section's chord
    cl /= af.scale
    cd /= af.scale

    return cl, cd
end

end  # module
