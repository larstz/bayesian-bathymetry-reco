export nrmse, relL2, relLinf

nrmse(b, bref) = 100 * sqrt(mean(abs2, b .- bref)) / (maximum(bref) - minimum(bref))
relL2(b, bref) = 100 * sqrt(sum(abs2, b .- bref)) / sqrt(sum(abs2, bref))
relLinf(b, bref) = 100 * maximum(abs.(b .- bref)) / maximum(abs.(bref))