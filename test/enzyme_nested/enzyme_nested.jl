using Enzyme
using PreallocationTools
using ForwardDiff
using Test

include(joinpath(@__DIR__, "..", "claytonsample.jl"))

@info "Nested Enzyme tests" VERSION pkgversion(Enzyme)

@testset "Second order: Enzyme over Enzyme" begin
    stod = DiffCache(similar(randmat))
    loss(τ, cache) = sum(abs2, claytonsample!(cache, τ, 0.0))
    # `sum(abs2, sto)` written out without a cache: with α = 0 the first column is
    # zero and the third does not depend on τ.
    reference(τ) = sum(axes(randmat, 1)) do i
        u, v = randmat[i, 1], randmat[i, 2]
        (1 - u^(-τ) + u^(-τ) * v^(-(τ / (1 + τ))))^(-2 / τ)
    end
    d2_ref = ForwardDiff.derivative(τ -> ForwardDiff.derivative(reference, τ), 0.3)

    dloss_f(τ, cache) = only(
        Enzyme.autodiff(Forward, loss, Duplicated(τ, 1.0), Const(cache))
    )
    dloss_r(τ, cache) = Enzyme.autodiff(Reverse, loss, Active, Active(τ), Const(cache))[1][1]

    # Forward over forward. Both nesting levels resolve a hidden shadow for
    # the same cache; the tests below rely on the registry keeping the
    # forward-rule and reverse-rule lanes disjoint so the levels never share
    # a shadow buffer in mixed-mode nesting.
    d2_ff = only(
        Enzyme.autodiff(
            set_runtime_activity(Forward), Const(dloss_f), Duplicated(0.3, 1.0), Const(stod)
        )
    )
    @test d2_ff ≈ d2_ref

    # Forward over reverse.
    d2_fr = only(
        Enzyme.autodiff(
            set_runtime_activity(Forward), Const(dloss_r), Duplicated(0.3, 1.0), Const(stod)
        )
    )
    @test d2_fr ≈ d2_ref

    # Reverse over forward.
    d2_rf = Enzyme.autodiff(
        set_runtime_activity(Reverse), dloss_f, Active, Active(0.3), Const(stod)
    )[1][1]
    @test d2_rf ≈ d2_ref
end
