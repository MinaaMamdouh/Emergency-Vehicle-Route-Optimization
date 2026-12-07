"""Map drawing helpers shared by the analysis and the Streamlit UI."""

import matplotlib.pyplot as plt


def draw_network(scenario, ax, route=None, second_route=None, title=None):
    net = scenario.network
    for e in net.edges:
        x1, y1 = net.coord(e.u)
        x2, y2 = net.coord(e.v)
        if e.index in scenario.closed:
            ax.plot([x1, x2], [y1, y2], color="red", linestyle=":",
                    linewidth=1.2, zorder=1)
        elif e.arterial:
            ax.plot([x1, x2], [y1, y2], color="#bbbbbb", linewidth=3, zorder=1)
        else:
            ax.plot([x1, x2], [y1, y2], color="#dddddd", linewidth=1.5, zorder=1)

    if route:
        xs = [net.coord(n)[0] for n in route]
        ys = [net.coord(n)[1] for n in route]
        ax.plot(xs, ys, "-o", color="#1f77b4", markersize=4, linewidth=2.5,
                zorder=3, label="route")
    if second_route:
        xs = [net.coord(n)[0] for n in second_route]
        ys = [net.coord(n)[1] for n in second_route]
        ax.plot(xs, ys, "--s", color="#2ca02c", markersize=3, linewidth=1.8,
                zorder=2, label="Dijkstra baseline")

    for node, color, label in [(scenario.start, "green", "start"),
                               (scenario.goal, "darkred", "destination")]:
        x, y = net.coord(node)
        ax.scatter([x], [y], s=140, color=color, zorder=4, marker="*")
        ax.annotate(label, (x, y), textcoords="offset points",
                    xytext=(6, 6), fontsize=9, fontweight="bold")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    if title:
        ax.set_title(title)
    ax.set_xlim(-0.6, net.cols - 0.4)
    ax.set_ylim(-0.6, net.rows - 0.4)
    return ax
