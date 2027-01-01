"""Publication-sized vector plots and matching antialiased Windows PNGs, with no extra packages."""
import math
from pathlib import Path
from html import escape
import ctypes as ct
import uuid

from outputs import put,safe
from guard import require

INK="182D39"
MUTED="455F6F"
GRID="D7E1E6"
FAINT="F1F6F8"
BLUE="0072B2"
SKY="56B4E9"
GREEN="009E73"
RED="D55E00"
ORANGE="E69F00"
PINK="CC79A7"
WHITE="FFFFFF"
PALETTE=(BLUE,RED,GREEN,PINK,ORANGE)
F=ct.c_float
H=ct.c_void_p
U=ct.c_uint
ptr=ct.byref


class Point(ct.Structure):
    _fields_=[("x",F),("y",F)]


class Rect(ct.Structure):
    _fields_=[("x",F),("y",F),("w",F),("h",F)]


class Startup(ct.Structure):
    _fields_=[("version",U),("callback",H),("thread",ct.c_int),("external",ct.c_int)]


def argb(color,alpha=255):
    return U((int(alpha)<<24)+int(color,16))


def nice(lo,hi,count=5):
    """Equispaced readable ticks spanning the full data range."""
    if hi<=lo:
        lo,hi=lo-1,lo+1
    raw=(hi-lo)/count
    power=10**math.floor(math.log10(raw))
    step=next(x*power for x in (1,2,2.5,5,10) if x*power>=raw)
    return [step*j for j in range(math.floor(lo/step),math.ceil(hi/step)+1)]


def linear(lo,hi,a,b):
    require(hi>lo,"Non-positive axis range")
    return lambda x:a+(b-a)*(x-lo)/(hi-lo)


class Canvas:
    """One logical unit is a CSS pixel. Export each figure at double density by default."""
    def __init__(self,width,height,title,scale=2):
        self.w,self.h,self.s=width,height,scale
        self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                  f'viewBox="0 0 {width} {height}"><title>{escape(title)}</title>']
        self.api=ct.WinDLL("gdiplus.dll")
        self.token,self.bitmap,self.g,self.family=H(),H(),H(),H()
        data=Startup(1,None,0,0)
        self.call("GdiplusStartup",ptr(self.token),ptr(data),None)
        self.call("GdipCreateBitmapFromScan0",width*scale,height*scale,0,0x26200A,None,ptr(self.bitmap))
        self.call("GdipGetImageGraphicsContext",self.bitmap,ptr(self.g))
        self.call("GdipSetSmoothingMode",self.g,4)
        self.call("GdipSetTextRenderingHint",self.g,4)
        self.call("GdipCreateFontFamilyFromName",ct.c_wchar_p("Segoe UI"),None,ptr(self.family))
        self.pens,self.brushes,self.fonts,self.formats={},{},{},{}
        self.rect(0,0,width,height,WHITE)

    def call(self,name,*args):
        code=getattr(self.api,name)(*args)
        if code:
            raise RuntimeError(f"{name} returned {code}")

    def brush(self,color,alpha=255):
        key=(color,alpha)
        if key not in self.brushes:
            h=H()
            self.call("GdipCreateSolidFill",argb(color,alpha),ptr(h))
            self.brushes[key]=h
        return self.brushes[key]

    def pen(self,color,width,alpha):
        key=(color,width,alpha)
        if key not in self.pens:
            h=H()
            self.call("GdipCreatePen1",argb(color,alpha),F(width*self.s),2,ptr(h))
            self.call("GdipSetPenLineJoin",h,2)
            self.pens[key]=h
        return self.pens[key]

    def rect(self,x,y,w,h,color,alpha=255):
        self.svg.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" '
                        f'fill="#{color}" fill-opacity="{alpha/255:.4g}"/>')
        self.call("GdipFillRectangle",self.g,self.brush(color,alpha),*(F(v*self.s) for v in (x,y,w,h)))

    def points(self,xy):
        pts=(Point*len(xy))(*(Point(float(x*self.s),float(y*self.s)) for x,y in xy))
        return pts," ".join(f"{x:.3f},{y:.3f}" for x,y in xy)

    def line(self,xy,color=INK,width=1,alpha=255):
        if len(xy)<2:
            return
        points,coords=self.points(xy)
        self.svg.append(f'<polyline points="{coords}" stroke="#{color}" stroke-width="{width:g}" '
                        f'stroke-opacity="{alpha/255:.4g}" stroke-linejoin="round" fill="none"/>')
        self.call("GdipDrawLines",self.g,self.pen(color,width,alpha),points,len(xy))

    def polygon(self,xy,color=BLUE,alpha=65):
        points,coords=self.points(xy)
        self.svg.append(f'<polygon points="{coords}" fill="#{color}" fill-opacity="{alpha/255:.4g}"/>')
        self.call("GdipFillPolygon",self.g,self.brush(color,alpha),points,len(xy),0)

    def dot(self,x,y,r,color,alpha=255):
        self.svg.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}" fill="#{color}" '
                        f'fill-opacity="{alpha/255:.4g}"/>')
        self.call("GdipFillEllipse",self.g,self.brush(color,alpha),
                  *(F(v*self.s) for v in (x-r,y-r,2*r,2*r)))

    def text(self,x,y,text,size=14,color=INK,bold=False,align="left"):
        text=str(text)
        require(size>=11,"Labels must be at least 7.5 points")
        key=(size,bold)
        if key not in self.fonts:
            f=H()
            self.call("GdipCreateFont",self.family,F(size*self.s),int(bold),2,ptr(f))
            self.fonts[key]=f
        i=["left","center","right"].index(align)
        if i not in self.formats:
            f=H()
            self.call("GdipCreateStringFormat",0x1000|0x4000,0,ptr(f))
            self.call("GdipSetStringFormatAlign",f,i)
            self.call("GdipSetStringFormatLineAlign",f,1)
            self.formats[i]=f
        a=["start","middle","end"][i]
        self.svg.append(f'<text x="{x:g}" y="{y+size*.345:g}" font-family="Segoe UI,Arial,sans-serif" '
                        f'font-size="{size}" fill="#{color}" text-anchor="{a}" '
                        f'font-weight="{700 if bold else 400}">{escape(text)}</text>')
        r=Rect((x-self.w*i/2)*self.s,(y-1.4*size)*self.s,self.w*self.s,2.8*size*self.s)
        self.call("GdipDrawString",self.g,ct.c_wchar_p(text),-1,self.fonts[key],ptr(r),
                  self.formats[i],self.brush(color))

    def title(self,name,subtitle):
        self.rect(32,25,6,51,BLUE)
        self.text(52,37,name,25,INK,True)
        self.text(52,67,subtitle,15,MUTED)

    def save(self,path):
        png=safe(Path(path).with_suffix(".png"))
        tmp=png.with_suffix(".part.png")
        enc=(ct.c_ubyte*16).from_buffer_copy(uuid.UUID("557cf406-1a04-11d3-9a73-0000f81ef32e").bytes_le)
        self.call("GdipSaveImageToFile",self.bitmap,ct.c_wchar_p(str(tmp)),ptr(enc),None)
        put(png,tmp.read_bytes())
        tmp.unlink()
        put(png.with_suffix(".svg"),"\n".join(self.svg+["</svg>"]))
        self.close()

    def close(self):
        for items,fn in [(self.pens,"GdipDeletePen"),(self.brushes,"GdipDeleteBrush"),
                         (self.fonts,"GdipDeleteFont"),(self.formats,"GdipDeleteStringFormat")]:
            for v in items.values():
                self.call(fn,v)
        self.call("GdipDeleteFontFamily",self.family)
        self.call("GdipDeleteGraphics",self.g)
        self.call("GdipDisposeImage",self.bitmap)
        self.api.GdiplusShutdown(self.token)


def axes(canvas,x,y,w,h,xticks,yticks,highlight=None,size=12):
    """Ticks are supplied as pairs of absolute plot coordinates and formatted labels."""
    for yy,label in yticks:
        canvas.line([(x,yy),(x+w,yy)],GRID,.9)
        canvas.text(x-7,yy,label,size,MUTED,align="right")
    for xx,label in xticks:
        canvas.line([(xx,y+h),(xx,y+h+5)],MUTED,1)
        canvas.text(xx,y+h+16,label,size,MUTED,align="center")
    if highlight is not None:
        canvas.line([(highlight,y),(highlight,y+h)],ORANGE,1.6,190)
    canvas.line([(x,y),(x,y+h),(x+w,y+h)],MUTED,1)
