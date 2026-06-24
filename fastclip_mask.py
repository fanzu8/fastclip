#!/usr/bin/env python3
import argparse, os, subprocess, sys, tempfile, re

try:
    import cv2; import numpy as np
except ImportError:
    print("pip install --break-system-packages opencv-python"); sys.exit(1)
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("pip install --break-system-packages Pillow"); sys.exit(1)

FONT_CANDIDATES = ["PingFang SC","Heiti SC","STHeiti","Microsoft YaHei","Noto Sans CJK SC"]
MT_NAMES = ["blur","mosaic","both"]
MT_KEYS = ["blur","mosaic","both"]

def find_font():
    for n in FONT_CANDIDATES:
        r = subprocess.run(['fc-match','--format=%{file}',n],capture_output=True,text=True,timeout=5)
        p = r.stdout.strip()
        if p and os.path.exists(p) and p.lower().endswith(('.ttf','.ttc','.otf')): return p,n
    return None,"PingFang SC"

def put_txt(draw, text, xy, sz, color, fp):
    try: f = ImageFont.truetype(fp,sz) if fp else ImageFont.load_default()
    except: f = ImageFont.load_default()
    draw.text(xy,text,font=f,fill=color)

def mask_filters(mt, w, h):
    mw,mh = max(4,w//12),max(4,h//12)
    if mt == "blur": return f"gblur=sigma=15"
    elif mt == "mosaic": return f"scale={mw}:{mh}:flags=neighbor,scale={w}:{h}:flags=neighbor"
    else: return f"gblur=sigma=15,scale={mw}:{mh}:flags=neighbor,scale={w}:{h}:flags=neighbor"

def ass_max_text_width(ass_file, fp, fs):
    try:
        f = ImageFont.truetype(fp, fs)
        td = ImageDraw.Draw(Image.new('RGB', (1,1)))
        mw = 0
        with open(ass_file) as fh:
            for line in fh:
                if not line.startswith('Dialogue:'): continue
                fields = _ass_split(line)
                if not fields: continue
                txt = re.sub(r'\{[^}]*\}', '', fields[9])
                for t in txt.split('\\N'):
                    b = td.textbbox((0,0), t, font=f)
                    mw = max(mw, b[2] - b[0])
        return mw if mw > 0 else int(fs * 10)
    except:
        return int(fs * 10)

def ass_max_lines(ass_file):
    try:
        mx = 1
        with open(ass_file) as fh:
            for line in fh:
                if not line.startswith('Dialogue:'): continue
                fields = _ass_split(line)
                if not fields: continue
                txt = re.sub(r'\{[^}]*\}', '', fields[9])
                n = len(txt.split('\\N'))
                mx = max(mx, n)
        return mx
    except:
        return 2

def _ass_split(line):
    """Split an ASS Dialogue line into its 10 fields.
    Handles commas inside timestamps (h:mm:ss,cc) and corrupted fields."""
    if not line.startswith('Dialogue:'):
        return None
    rest = line[len('Dialogue:'):]
    # Match with timestamp-aware regex, permissive for margin fields
    m = re.match(
        r'^\s*'
        r'([^,]+),'
        r'(\d+:\d+:\d+(?:[.,]\d+)?),'
        r'(\d+:\d+:\d+(?:[.,]\d+)?),'
        r'([^,]*),([^,]*),'
        r'([^,]*),([^,]*),([^,]*),'
        r'([^,]*),'
        r'(.*)$',
        rest
    )
    if m:
        return [m.group(i) for i in range(1, 11)]
    return None


def _clean_ass_field(v):
    """Strip ASS override tags and non-numeric junk from a margin/effect field."""
    v = re.sub(r'\{[^}]*\}', '', v)
    v = v.lstrip(',')
    digits = re.sub(r'\D', '', v)
    return digits if digits else '0'


def update_ass(fs, fn, ass_file, pos=None, ow=640, oh=480):
    if not os.path.exists(ass_file):
        print(f"ASS file not found: {ass_file}"); return
    with open(ass_file,'r') as f: content = f.read()
    content = re.sub(r'^PlayRes[XY]:\s*\d+\s*$', '', content, flags=re.MULTILINE)
    content = re.sub(r'^(\[Script Info\])', r'\1\nPlayResX: ' + str(ow) + '\nPlayResY: ' + str(oh), content)
    style = f"Style: Default,{fn},{fs},&H00FFFFFF,&H000000FF,&H80000000,&H80000000,0,0,0,0,100,100,0,0,1,2,0,5,0,0,0,1"

    def fix_line(line):
        if not line.startswith('Dialogue:'):
            return line
        fields = _ass_split(line)
        if not fields:
            return line
        # [Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text]
        if pos:
            # Clean margin/effect fields — they may have junk from previous corrupt runs
            fields[5] = _clean_ass_field(fields[5])  # MarginL
            fields[6] = _clean_ass_field(fields[6])  # MarginR
            fields[7] = _clean_ass_field(fields[7])  # MarginV
            fields[8] = ''  # Effect — must be empty per spec
            txt = fields[9]
            txt = re.sub(r'\{[^}]*\}', '', txt)
            txt = txt.strip().lstrip(',')
            cx, cy = pos
            fields[9] = f"{{\\pos({cx},{cy})}}{txt}"
        else:
            txt = fields[9]
            txt = re.sub(r'\{[^}]*\}', '', txt)
            txt = txt.strip().lstrip(',')
            fields[9] = txt
        return 'Dialogue: ' + ','.join(fields)

    lines = content.split('\n')
    lines = [fix_line(l) for l in lines]
    content = '\n'.join(lines)
    content = re.sub(r'^Style: Default,.*', style, content, flags=re.MULTILINE)
    with open(ass_file,'w') as f: f.write(content)
    if pos:
        print(f"ASS updated: font={fs} pos=({pos[0]},{pos[1]})")
    else:
        print(f"ASS updated: font={fs}")

class MaskTool:
    WIN = "vp-mask"
    CLR = [(0,255,0),(255,200,0),(0,200,255),(200,100,255),(255,100,100)]

    def __init__(self, path, fp, fn, scale, out_w=1280, out_h=720, max_tw=0, max_ln=2):
        self.orig = cv2.imread(path)
        self.scale = scale
        self.img = self.orig.copy()
        self.h,self.w = self.img.shape[:2]
        self.oh,self.ow = self.orig.shape[:2]
        self.ow_out, self.oh_out = out_w, out_h
        self.fp,self.fn = fp,fn
        self.max_tw = max_tw
        self.max_ln = max_ln
        self.rects = []
        self.drag = False
        self.x0=self.y0=self.x1=self.y1=0
        self.fs = 66
        self.bg_a = 7
        self.mi = 0
        self.sub_mode = False
        self.sub_nx = 0.5
        self.sub_ny = 0.88
        self.dirty = True
        self.disp_w = int(self.w*scale)
        self.disp_h = int(self.h*scale)

    def _draw(self):
        d = self.img.copy()
        H,W = self.h,self.w

        # subtitle preview
        fs_scale = max(12,int(self.fs*self.oh/self.oh_out))
        ch,en = "你好，这是双语字幕","Hello, this is a bilingual subtitle"
        try:
            f = ImageFont.truetype(self.fp,fs_scale)
            td = ImageDraw.Draw(Image.new('RGB',(1,1)))
            cb = td.textbbox((0,0),ch,font=f)
            eb = td.textbbox((0,0),en,font=f)
            cw,ch_h=cb[2]-cb[0],cb[3]-cb[1]
            ew,eh=eb[2]-eb[0],eb[3]-eb[1]
        except:
            cw=ch_h=ew=eh=30
        lh = max(int(fs_scale * 1.0), 30)
        bh = lh * self.max_ln + 12
        if self.max_tw:
            bw_scale = int(self.max_tw * self.oh / self.oh_out) if self.oh != self.oh_out else self.max_tw
            bw = min(W - 24, bw_scale + 24)
        else:
            bw = max(cw,ew) + 18
        box_cx = int(W * self.sub_nx)
        box_cy = int(H * self.sub_ny)
        bx = max(0, min(W - bw, box_cx - bw // 2))
        by = max(0, min(H - bh, box_cy - bh // 2))
        fc_x = bx + bw // 2
        fc_y = by + bh // 2
        if self.bg_a:
            a = self.bg_a / 10.0
            ov = d.copy()
            cv2.rectangle(ov,(bx,by),(bx+bw,by+bh),(0,0,0),-1)
            cv2.addWeighted(ov,a,d,1.0-a,0,d)
            if self.sub_mode:
                cv2.rectangle(d,(bx-3,by-3),(bx+bw+3,by+bh+3),(0,255,255),2)
            else:
                cv2.rectangle(d,(bx,by),(bx+bw,by+bh),(80,80,80),1)
        pil = Image.fromarray(cv2.cvtColor(d,cv2.COLOR_BGR2RGB))
        dd = ImageDraw.Draw(pil)
        put_txt(dd,ch,(fc_x-cw//2,fc_y-ch_h-eh//2),fs_scale,(255,255,255),self.fp)
        put_txt(dd,en,(fc_x-ew//2,fc_y+eh//2+2),fs_scale,(200,200,200),self.fp)
        d = cv2.cvtColor(np.array(pil),cv2.COLOR_RGB2BGR)

        # draw rects
        for i,(x,y,w,h,mt) in enumerate(self.rects):
            c = self.CLR[i%len(self.CLR)]
            cv2.rectangle(d,(x,y),(x+w,y+h),c,2)
            cv2.line(d,(x,y),(x+w,y+h),(c[0]//2,c[1]//2,c[2]//2),1)
            cv2.line(d,(x+w,y),(x,y+h),(c[0]//2,c[1]//2,c[2]//2),1)
            pil = Image.fromarray(cv2.cvtColor(d,cv2.COLOR_BGR2RGB))
            dd = ImageDraw.Draw(pil)
            put_txt(dd,f"#{i+1} {MT_NAMES[mt]}",(x+3,y+2),13,c,self.fp)
            d = cv2.cvtColor(np.array(pil),cv2.COLOR_RGB2BGR)

        # current drag
        if self.drag:
            x0,y0=min(self.x0,self.x1),min(self.y0,self.y1)
            x1,y1=max(self.x0,self.x1),max(self.y0,self.y1)
            ov = d.copy()
            cv2.rectangle(ov,(x0,y0),(x1,y1),(255,165,0),-1)
            cv2.addWeighted(ov,0.25,d,0.75,0,d)
            cv2.rectangle(d,(x0,y0),(x1,y1),(0,200,255),2)
            pil = Image.fromarray(cv2.cvtColor(d,cv2.COLOR_BGR2RGB))
            dd = ImageDraw.Draw(pil)
            put_txt(dd,f"{MT_NAMES[self.mi]} {x1-x0}x{y1-y0}",(x0+3,y0+2),13,(0,200,255),self.fp)
            d = cv2.cvtColor(np.array(pil),cv2.COLOR_RGB2BGR)

        # top HUD
        pil = Image.fromarray(cv2.cvtColor(d,cv2.COLOR_BGR2RGB))
        dd = ImageDraw.Draw(pil)
        overlay = d.copy()
        cv2.rectangle(overlay,(0,0),(W,170),(0,0,0),-1)
        cv2.addWeighted(overlay,0.65,d,0.35,0,d)
        d = cv2.cvtColor(np.array(pil),cv2.COLOR_RGB2BGR)
        pil = Image.fromarray(cv2.cvtColor(d,cv2.COLOR_RGB2BGR))
        dd = ImageDraw.Draw(pil)
        y = 4
        bg_lbl = f"bg:{self.bg_a*10}%" if self.bg_a else "no bg"
        mode_lbl = "[P] subtitle" if self.sub_mode else "[P] mask"
        put_txt(dd,f"{mode_lbl}  |  [M] mask:{MT_NAMES[self.mi]}  [B] {bg_lbl}  [+/-] size:{self.fs}",(8,y),15,(255,255,255),self.fp); y+=18
        put_txt(dd,f"[Del] undo  [Space] confirm  [Esc] cancel",(8,y),15,(255,255,255),self.fp); y+=18
        put_txt(dd,f"font:{self.fn}  rects:{len(self.rects)}",(8,y),15,(200,220,255),self.fp); y+=18
        put_txt(dd,f"source:{self.ow}x{self.oh}  output:{self.ow_out}x{self.oh_out}",(8,y),14,(180,200,230),self.fp)
        d = cv2.cvtColor(np.array(pil),cv2.COLOR_RGB2BGR)

        disp = cv2.resize(d,(self.disp_w,self.disp_h),interpolation=cv2.INTER_NEAREST)
        cv2.imshow(self.WIN,disp)
        self.dirty = False

    def _ms(self, ev, x, y, fl, pr):
        img_x = max(0,min(self.w,int(x/self.scale)))
        img_y = max(0,min(self.h,int(y/self.scale)))
        if self.sub_mode:
            if ev == cv2.EVENT_LBUTTONDOWN:
                self.drag=True; self.dirty=True
            elif ev == cv2.EVENT_MOUSEMOVE and self.drag:
                self.sub_nx = img_x / self.w
                self.sub_ny = img_y / self.h
                self.dirty=True
            elif ev == cv2.EVENT_LBUTTONUP:
                self.drag=False; self.dirty=True
        else:
            if ev == cv2.EVENT_LBUTTONDOWN:
                self.drag=True;self.x0=self.x1=img_x;self.y0=self.y1=img_y;self.dirty=True
            elif ev == cv2.EVENT_MOUSEMOVE and self.drag:
                self.x1=img_x;self.y1=img_y;self.dirty=True
            elif ev == cv2.EVENT_LBUTTONUP:
                self.drag=False
                if abs(self.x1-self.x0)>5 and abs(self.y1-self.y0)>5:
                    x0,y0=min(self.x0,self.x1),min(self.y0,self.y1)
                    x1,y1=max(self.x0,self.x1),max(self.y0,self.y1)
                    w,h=x1-x0,y1-y0
                    if w>4 and h>4: self.rects.append((x0,y0,w,h,self.mi))
                self.dirty=True

    def run(self):
        cv2.namedWindow(self.WIN,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WIN,self.disp_w,self.disp_h)
        cv2.setMouseCallback(self.WIN,self._ms)
        self._draw()
        while True:
            if self.dirty: self._draw()
            k = cv2.waitKey(30) & 0xFF
            if k in (13,32): break
            if k in (27,ord('q')): return None
            if k in (8,127):
                if self.rects: self.rects.pop();self.dirty=True
            if k in (ord('+'),ord('=')): self.fs=min(120,self.fs+4);self.dirty=True
            if k in (ord('-'),ord('_')): self.fs=max(14,self.fs-4);self.dirty=True
            if k in (ord('b'),ord('B')): self.bg_a=(self.bg_a+1)%11;self.dirty=True
            if k in (ord('m'),ord('M')): self.mi=(self.mi+1)%3;self.dirty=True
            if k in (ord('p'),ord('P')): self.sub_mode=not self.sub_mode;self.dirty=True
        cv2.destroyAllWindows()
        return self.rects,self.fs,self.bg_a,self.sub_nx,self.sub_ny


def get_video_fps(path):
    r = subprocess.run(['ffprobe','-v','error',
        '-select_streams','v:0','-show_entries','stream=r_frame_rate',
        '-of','default=noprint_wrappers=1:nokey=1',path],
        capture_output=True,text=True,check=True)
    num,den = map(int,r.stdout.strip().split('/'))
    return num/den

def get_video_size(path):
    r = subprocess.run(['ffprobe','-v','error',
        '-select_streams','v:0','-show_entries','stream=width,height',
        '-of','csv=s=x:p=0',path],capture_output=True,text=True,check=True)
    w,h = map(int,r.stdout.strip().split('x'))
    return w,h


def get_video_duration(path):
    r = subprocess.run(['ffprobe','-v','error',
        '-show_entries','format=duration',
        '-of','default=noprint_wrappers=1:nokey=1',path],
        capture_output=True,text=True,check=True)
    return float(r.stdout.strip())

def _frame_to_ts(frame, fps):
    total_s = frame / fps
    h = int(total_s // 3600)
    m = int((total_s % 3600) // 60)
    s = total_s % 60
    return f"{h}:{m:02d}:{s:06.3f}"

def grab_frame(video, ts, out):
    cmd = ['ffmpeg','-y','-i',video]
    if ts: cmd += ['-ss',ts]
    cmd += ['-vframes','1','-q:v','2',out]
    subprocess.run(cmd,capture_output=True,check=True)


def _parse_bleep_segs(ass_file, bleep_words):
    """Return [(start, end), ...] time ranges. If any segment text matches,
    the ENTIRE segment is bleeped."""
    pat = re.compile(bleep_words, re.IGNORECASE)
    raw_ranges = []
    with open(ass_file, encoding='utf-8') as f:
        for line in f:
            if not line.startswith('Dialogue:'):
                continue
            line = re.sub(r'(\d+:\d+:\d+),(\d+)', r'\1.\2', line)
            parts = line.split(',', 9)
            if len(parts) < 10:
                continue
            st = _ts(parts[1].strip())
            et = _ts(parts[2].strip())
            txt = parts[9].strip()
            txt_clean = re.sub(r'\{[^}]*\}', '', txt).split('\\N')[0]
            if pat.search(txt_clean):
                raw_ranges.append((st, et))
    if not raw_ranges:
        return []
    raw_ranges.sort()
    merged = [list(raw_ranges[0])]
    for r in raw_ranges[1:]:
        if r[0] <= merged[-1][1] + 0.1:
            merged[-1][1] = max(merged[-1][1], r[1])
        else:
            merged.append(list(r))
    return [(round(s, 3), round(e, 3)) for s, e in merged]


def _ts(t):
    t = t.replace(',', '.')
    h, m, s = t.split(':')
    return int(h) * 3600 + int(m) * 60 + float(s)


def _fmt_ts(sec):
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f'{h:01d}:{m:02d}:{s:06.3f}'


def main():
    p = argparse.ArgumentParser(description='Interactive video mask + subtitle burn-in tool')
    p.add_argument('--input-video',required=True,help='Input video')
    p.add_argument('--input-subtitle',default=None,help='ASS subtitle file for burn-in (default {video_name}.ass)')
    p.add_argument('--ss',default=None,help='Frame number for the capture frame used in GUI to mark mask regions and subtitle position/size. Supports frame number (--ss 102) or timestamp (--ss 1:30)')
    p.add_argument('--size',default=None,help='Output resolution e.g. 1280x720 (default source resolution)')
    p.add_argument('--scale',type=float,default=1.0,help='GUI window zoom factor — display only, no effect on output. 0.5 = half size (default 1.0)')
    p.add_argument('--output','-o',default=None,help='Output file path (default auto-versioned: {name}-masked-v{n}.mp4)')
    p.add_argument('--dry-run',action='store_true',help='Print ffmpeg command without running')
    p.add_argument('--bleep-words',default=None,help='Regex patterns for words to bleep e.g. "fuck|shit|操", matched case-insensitively. The ENTIRE subtitle segment containing a match is bleeped, not just the word itself.')
    args = p.parse_args()

    vw,vh = get_video_size(args.input_video)
    if args.size and 'x' in args.size:
        ow,oh = map(int,args.size.lower().split('x'))
    else:
        ow,oh = vw,vh
    ass_file = args.input_subtitle or os.path.splitext(args.input_video)[0] + '.ass'

    if not os.path.exists(ass_file):
        print(f"Error: ASS file not found: {ass_file}"); sys.exit(1)

    bleep_ranges = []
    if args.bleep_words:
        bleep_ranges = _parse_bleep_segs(ass_file, args.bleep_words)
        if bleep_ranges:
            print(f"\nBleep {len(bleep_ranges)} range(s): /{args.bleep_words}/")
            for s, e in bleep_ranges:
                print(f"  {_fmt_ts(s)} - {_fmt_ts(e)} ({e-s:.2f}s)")
        else:
            print(f"\nNo bleep matches for /{args.bleep_words}/")

    if args.dry_run:
        print("\n[--dry-run] Not executed")
        return

    fp,fn = find_font()
    if fp: print(f"Font: {fn}")

    ss_ts = None
    if args.ss:
        if args.ss.isdigit():
            fps = get_video_fps(args.input_video)
            ss_ts = _frame_to_ts(int(args.ss), fps)
            print(f"[frame] frame #{args.ss} @ {ss_ts} (fps={fps:.2f})")
        else:
            ss_ts = args.ss
            print(f"[frame] {args.input_video} @ {ss_ts}")

    tf = os.path.join(tempfile.gettempdir(),'vp_mask_frame.jpg')
    grab_frame(args.input_video,ss_ts,tf)

    print(f"\n{'='*60}")
    print(f"  Usage: python3 fastclip_mask.py --input-video input.mp4 --input-subtitle subs.ass")
    print(f"  e.g.:  python3 fastclip_mask.py --input-video input.mp4 --input-subtitle subs.ass --size 1280x720")
    print(f"{'='*60}")
    print(f"  Controls:")
    print(f"  [Drag]    Draw rectangle -> add mask region     [M] Cycle mask type")
    print(f"  [B]       Subtitle bg opacity (0=none, 10=full) [+/-] Font size")
    print(f"  [P]       Toggle mask/subtitle drag mode        [Del] Undo")
    print(f"  [Space]   Confirm                               [Esc] Cancel")
    print(f"{'='*60}\n")

    max_tw = ass_max_text_width(ass_file, fp, 66)
    max_ln = ass_max_lines(ass_file)
    mt = MaskTool(tf,fp,fn,args.scale,ow,oh,max_tw,max_ln)
    print(f"Canvas: {mt.ow}x{mt.oh}  (window scale {args.scale}x)")
    r = mt.run()
    if os.path.exists(tf): os.unlink(tf)
    if r is None: print("Cancelled"); return
    rects,fs,bg_a,sub_nx,sub_ny = r

    print(f"\n{'='*60}")
    if rects:
        for i,(x,y,w,h,mti) in enumerate(rects):
            print(f"  Region #{i+1}: {MT_NAMES[mti]} {w}x{h} @({x},{y})")
    else:
        print("  No mask regions (subtitle only)")
    print(f"  Font size: {fs}  Background: {bg_a}/10")
    print(f"  Subtitle pos: ({sub_nx:.2f}, {sub_ny:.2f})")
    print(f"{'='*60}")

    parts = []
    if rects:
        x0,y0,w0,h0,mt0 = rects[0]
        mf0 = mask_filters(MT_KEYS[mt0], w0, h0)
        parts.append(f"[0:v]split=2[ms][mb]")
        if len(rects) == 1:
            parts.append(f"[ms]crop={w0}:{h0}:{x0}:{y0},{mf0}[m0]")
            parts.append(f"[mb][m0]overlay={x0}:{y0}[v]")
        else:
            parts.append(f"[ms]crop={w0}:{h0}:{x0}:{y0},{mf0}[m0]")
            parts.append(f"[mb][m0]overlay={x0}:{y0},split=2[va0][vb0]")
            for i in range(1, len(rects)-1):
                x,y,w,h,mti = rects[i]
                mf = mask_filters(MT_KEYS[mti], w, h)
                parts.append(f"[va{i-1}]crop={w}:{h}:{x}:{y},{mf}[m{i}]")
                parts.append(f"[vb{i-1}][m{i}]overlay={x}:{y},split=2[va{i}][vb{i}]")
            xl,yl,wl,hl,mtl = rects[-1]
            mfl = mask_filters(MT_KEYS[mtl], wl, hl)
            li = len(rects)-1
            parts.append(f"[va{li-1}]crop={wl}:{hl}:{xl}:{yl},{mfl}[m{li}]")
            parts.append(f"[vb{li-1}][m{li}]overlay={xl}:{yl}[v]")
        parts.append(f"[v]scale={ow}:{oh}[vs]")
    else:
        parts.append(f"[0:v]scale={ow}:{oh}[vs]")

    max_tw = ass_max_text_width(ass_file, fp, fs)
    max_ln = ass_max_lines(ass_file)
    lh = max(int(fs * 1.0), 30)
    bh = lh * max_ln + 12
    bw = min(ow-24, max_tw + 24)
    box_cx = int(ow * sub_nx)
    box_cy = int(oh * sub_ny)
    bx = max(0, min(ow - bw, box_cx - bw // 2))
    by = max(0, min(oh - bh, box_cy - bh // 2))
    box_cx = bx + bw // 2
    box_cy = by + bh // 2
    update_ass(fs, fn, ass_file, (box_cx, box_cy), ow, oh)
    if bg_a:
        alph = bg_a / 10.0
        parts.append(f"[vs]drawbox=x={bx}:y={by}:w={bw}:h={bh}:color=black@{alph}:t=fill[vs2]")
        parts.append(f"[vs2]ass=filename={ass_file}[vout]")
    else:
        parts.append(f"[vs]ass=filename={ass_file}[vout]")

    print(f"\n=== ASS style (written to {ass_file}) ===\n")
    with open(ass_file) as f:
        for line in f:
            if line.startswith('Style:'): print(line.rstrip())

    if args.output:
        out = args.output
    else:
        base = os.path.splitext(os.path.basename(args.input_video))[0]
        pat = re.compile(rf'{re.escape(base)}-masked-v(\d+)\.mp4$')
        outdir = os.path.dirname(args.input_video) or '.'
        exist = [int(m.group(1)) for f in os.listdir(outdir) for m in [pat.match(f)] if m]
        ver = max(exist) + 1 if exist else 1
        out = os.path.join(outdir, f"{base}-masked-v{ver}.mp4")
    cmd = ['ffmpeg','-y']
    if ss_ts:
        cmd += ['-ss',ss_ts]
    cmd += ['-i',args.input_video]
    if bleep_ranges:
        expr = '+'.join(f'between(t,{s},{e})' for s, e in bleep_ranges)
        dur = get_video_duration(args.input_video)
        parts.append(
            f"[0:a]volume=enable='{expr}':volume=0[acln];"
            f"aevalsrc=sin(1000*2*PI*t):d={dur}:s=44100[tone];"
            f"[tone]volume=enable='not({expr})':volume=0[toneg];"
            f"[acln][toneg]amix=inputs=2:duration=first:weights=1 0.3[aout]"
        )
    cmd += ['-filter_complex',';'.join(parts)]
    if bleep_ranges:
        cmd += ['-map','[vout]','-map','[aout]']
    else:
        cmd += ['-map','[vout]','-map','0:a']
    cmd += ['-c:v','h264_videotoolbox','-b:v','2500k']
    cmd += ['-c:a','aac','-b:a','128k',out]

    print(' \\\n  '.join(cmd) + '\n')
    try:
        subprocess.run(cmd, check=True)
        print(f"Output video -> {out}")
    except subprocess.CalledProcessError:
            if os.path.exists(out):
                os.unlink(out)
                print(f"\nInterrupted — deleted partial: {out}")
            sys.exit(1)

if __name__ == '__main__':
    main()
