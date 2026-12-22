using Plots
using Measures
plot_font = "Computer Modern"

# Define desired sizes in points (for PDF output)
desired_width_pt = 390# 1 point in Plots.jl units

pt2LaTex = 72/72.27
textwidth = desired_width_pt*pt2LaTex # 390 points for PDF
plot_height = Int(round(390 * 0.618 * pt2LaTex)) # Golden ratio for height

half_width  = 0.48 * textwidth                 # matches width=0.48\textwidth in LaTeX
half_size   = (half_width, 0.8 * half_width)

add_theme(:custom, PlotTheme(
    fontfamily = plot_font,
    linewidth = 1,
    markersize = 2,
    labelfontsize = 10,
    tickfontsize = 10,
    legendfontsize = 10,
    titlefontsize = 10,
    framestyle = :box,
    label = nothing,
    margin = 4pt,
    size = (textwidth, plot_height),  # 390pt width for PDF
    dpi=72
))

scale = 1.5

add_theme(:custom_slides, PlotTheme(
    fontfamily = plot_font,
    linewidth = 1*scale,
    markersize = 2*scale,
    labelfontsize = 8*scale,
    tickfontsize = 8*scale,
    legendfontsize = 8*scale,
    titlefontsize = 8*scale,
    framestyle = :box,
    label = nothing,
    margin = 4pt,
    size = (textwidth, plot_height),  # 390pt width for PDF
    dpi=72
))