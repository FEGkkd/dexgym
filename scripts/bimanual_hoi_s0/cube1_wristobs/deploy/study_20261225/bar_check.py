# bar_check.py LOG [BAR]: every "NAME ALL kept ..." line of LOG against the bar (fc_46000): both totals above it (chris 2026-12-25 20:05: reach and beat the best robot policy in the exams), and each group kept and clean not below it (added by me, not by chris; a paired comparison with a second exam is proposed instead, open with chris)
import re,sys
BAR=dict(main=(43,32),slip=(24,15),old=(46,42),wide=(31,29),slick=(24,12),short=(19,16)); TOT=(187,146)
for l in open(sys.argv[1]):
    m=re.search(r"(\S+)\s+ALL kept (\d+) clean (\d+)",l)
    if not m or m.group(2)=="0": continue
    g={a:(int(b),int(c)) for a,b,c in re.findall(r"\| (\w+) (\d+)/\d+ clean (\d+)",l)}; bad=["%s %d/%d (bar %d/%d)"%(k,*g.get(k,(0,0)),*v) for k,v in BAR.items() if g.get(k,(0,0))[0]<v[0] or g.get(k,(0,0))[1]<v[1]]
    a,b=int(m.group(2)),int(m.group(3)); print("%-12s kept %d clean %d %s"%(m.group(1),a,b,"PASSES THE BAR" if not bad and a>TOT[0] and b>TOT[1] else "below in: "+", ".join(bad) if bad else "totals not above"))
