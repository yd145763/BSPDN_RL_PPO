import json,pickle,numpy as np,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
modes=["all","external","internal","none"];col={"all":"#2a6fdb","external":"#e0752d","internal":"#2fa36b","none":"#8a8a8a"}
fig,ax=plt.subplots(2,2,figsize=(12,8))
J=json.load(open("bspdn_hier/tile5x5/cap_modes.json"));W=pickle.load(open("bspdn_hier/tile5x5/cap_modes_waves.pkl","rb"))
for j,case in enumerate(["uniform","hotspot"]):
    a=ax[0,j]
    for m in modes:
        t,v=W[f"{case}/{m}"];a.plot(np.asarray(t)*1e9,(0.7-np.asarray(v))*1e3,color=col[m],lw=1.2,label=m,ls="--" if m in("internal","none") else "-")
    a.set_title(f"5x5 tile, {case}: worst-cell drop");a.set_xlabel("time (ns)");a.set_ylabel("VDD drop (mV)");a.legend(title="cap_mode");a.grid(alpha=.3)
C=json.load(open("bspdn_tiles/out/cap_modes.json"));D=np.load("bspdn_tiles/out/cap_modes_waves.npz")
names=["greedy repair (dynamic)"]+sorted({k.split("/")[0] for k in C if k.startswith("all ")})[:1]   # all P12.60_w40L840 (slit) or the saved run
a=ax[1,0]
for m in modes:
    t,v=D[f"{names[0]}__{m}"];a.plot(t*1e9,v,color=col[m],lw=1.2,label=m,ls="--" if m=="internal" else "-",zorder=3 if m in ("all","internal") else 1)
a.set_yscale("symlog",linthresh=100);a.axhline(700,color="k",lw=.8,ls=":");a.text(0.02,760,"VDD = 700 mV",fontsize=8)
a.set_title("10x10 chip, greedy repair: worst-tile drop");a.set_xlabel("time (ns)");a.set_ylabel("drop (mV, symlog)");a.legend(title="cap_mode");a.grid(alpha=.3)
a=ax[1,1];x=np.arange(2);bw=0.2
for i,m in enumerate(modes):
    vals=[C[f"{n}/{m}"]["worst_dynamic_mV"] for n in names];b=a.bar(x+(i-1.5)*bw,vals,bw,color=col[m],label=m)
    a.bar_label(b,fmt="%.0f",fontsize=7)
a.set_yscale("log");a.axhline(700,color="k",lw=.8,ls=":");a.set_xticks(x,names);a.set_ylabel("worst dynamic drop (mV, log)")
a.set_title("10x10 chip: worst dynamic drop by cap_mode");a.legend(title="cap_mode");a.grid(alpha=.3,axis="y")
fig.suptitle("Effect of capacitance mode (static IR drop is identical in every mode)");fig.tight_layout()
for p in ["bspdn_hier/tile5x5/figs/cap_modes.png","bspdn_tiles/out/figs/cap_modes_chip.png"]: fig.savefig(p,dpi=130)
