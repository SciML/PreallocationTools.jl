@testset "Second order: Enzyme with a scalar cache selector" begin
    function scalar_loss(x, cache)
        buffer = get_tmp(cache, x)
        buffer[1] = x^2
        return buffer[1]^2
    end
    dloss(x, cache) = only(Enzyme.autodiff(Forward, scalar_loss, Duplicated(x, 1.0), Const(cache)))
    x = -0.75
    for cache in (DiffCache(zeros(1)), FixedSizeDiffCache(zeros(1), 1))
        @test only(
            Enzyme.autodiff(
                set_runtime_activity(Forward), Const(dloss), Duplicated(x, 1.0), Const(cache)
            )
        ) == 12x^2
    end
end
