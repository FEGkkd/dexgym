s=open("eki.py").read(); a='"h1", ["h1_39000"]))   # whole clip'
if 'X41' not in s:
    assert s.count(a)==1; s=s.replace(a,'"h1", ["h1_39000"]))+((("x41", ["x_41000"]),) if os.environ.get("X41") else ())   # whole clip'); open("eki.py","w").write(s)
