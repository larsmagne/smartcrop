/*
 * smartcrop - remove letterbox / pillarbox / windowbox bars from JPEG movie
 * screenshots, but only when the black really looks like bars.
 *
 * Build:  cc -O2 -o smartcrop smartcrop.c -ljpeg
 * Usage:  smartcrop [options] in.jpg [out.jpg]
 *
 * How it decides
 * --------------
 * For each of the four sides we walk inwards from the image edge for as long
 * as the lines are "bar-like": flat, and at the same dark level as the
 * outermost line.  That gives a candidate bar, exactly like -trim would.
 *
 * Then we look at the few lines just inside the candidate boundary and
 * measure how much of the line's length is covered by picture ("coverage").
 * A real bar ends where the film frame starts, so picture appears along most
 * of the boundary at once: a "strong" edge.  A dark shot with a thing in the
 * middle ends at the tip of the thing, so only a small part of the boundary
 * is covered: a "weak" edge.
 *
 * Per axis (top+bottom, left+right):
 *   - both edges strong and about the same size   -> crop both
 *   - one strong, the other weak but black at least as far in (dark scene
 *     hiding one frame edge)                      -> crop both by the strong
 *                                                    side's amount (bars are
 *                                                    symmetric)
 *   - anything else                               -> leave the axis alone
 *
 * The two axes are analysed alternately, each restricted to what the other
 * axis kept, so windowboxed frames work.
 *
 * Finally, if the resulting box keeps less than half (-m) of the width or
 * of the height, it is implausibly small for a film frame and the image is
 * left completely untouched.
 *
 * Whatever box results (the film frame, or the whole image if no bars were
 * removed) is then centre-cropped to the display aspect ratio, 4:3 unless
 * changed with -r.
 *
 * Pixels are decoded to YCbCr and re-encoded from YCbCr with the source's
 * chroma subsampling, so there is no colour conversion round trip.  If no
 * crop is needed the input file is copied byte for byte.  With -n nothing is
 * written and the crop is printed as WxH+X+Y, which can be fed to
 * "jpegtran -crop" for a lossless crop.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <setjmp.h>
#include <unistd.h>
#include <jpeglib.h>

#define CELL   8   /* pixels per analysis cell along a line */
#define WINDOW 3   /* lines inspected just inside a candidate boundary */

/* ---- tunables (see usage) ---- */
static double opt_delta    = 3.0;   /* cell mean must differ this much from bar level */
static int    opt_maxblack = 40;    /* brightest luma a bar may have */
static double opt_coverage = 0.50;  /* boundary coverage needed for a "strong" edge */
static double opt_minkeep  = 0.50;  /* smallest plausible kept fraction of width/height */
static int    opt_rw = 4, opt_rh = 3; /* final aspect ratio; 0 = don't force one */
static int    opt_asym     = 0;     /* allow one-sided / asymmetric bars */
static int    opt_quality  = 92;
static int    opt_dryrun   = 0;
static int    opt_verbose  = 0;

/* ---- image ---- */
static unsigned char *img;          /* interleaved, luma is component 0 */
static int W, H, NC;

struct my_err { struct jpeg_error_mgr pub; jmp_buf jb; };

static void my_error_exit(j_common_ptr c)
{
    struct my_err *e = (struct my_err *)c->err;
    (*c->err->output_message)(c);
    longjmp(e->jb, 1);
}

/* axis 0: lines are rows, positions are columns.  axis 1: the reverse. */
static inline int luma(int axis, int line, int pos)
{
    return axis == 0 ? img[((size_t)line * W + pos) * NC]
                     : img[((size_t)pos * W + line) * NC];
}

/* Median luma of one line over positions [p0,p1). */
static int line_median(int axis, int line, int p0, int p1)
{
    int hist[256] = {0}, n = p1 - p0, acc = 0, v;
    for (int p = p0; p < p1; p++) hist[luma(axis, line, p)]++;
    for (v = 0; v < 256; v++) { acc += hist[v]; if (acc * 2 >= n) break; }
    return v;
}

/*
 * Count CELL-wide cells over positions [p0,p1), averaged over nlines lines
 * starting at 'line' and stepping by 'step', whose mean differs from 'level'
 * by more than opt_delta.
 */
static int lit_cells(int axis, int line, int step, int nlines,
                     int p0, int p1, int level, int *ncells)
{
    int cells = (p1 - p0) / CELL, lit = 0;
    for (int c = 0; c < cells; c++) {
        long sum = 0;
        for (int l = 0; l < nlines; l++)
            for (int k = 0; k < CELL; k++)
                sum += luma(axis, line + l * step, p0 + c * CELL + k);
        double d = (double)sum / (nlines * CELL) - level;
        if (d > opt_delta || d < -opt_delta) lit++;
    }
    *ncells = cells;
    return lit;
}

struct side {
    int    n;         /* candidate bar thickness in lines */
    double coverage;  /* fraction of the boundary covered by picture */
    int    level;     /* bar luma level */
    int    allblack;  /* the scan ran across the whole image */
};

/* Scan one side.  far=0: from line 0 upwards; far=1: from the last line down. */
static struct side scan_side(int axis, int far, int p0, int p1)
{
    struct side s = {0, 0.0, 0, 0};
    int nlines = axis == 0 ? H : W;
    int step = far ? -1 : 1;
    int first = far ? nlines - 1 : 0;
    int cells, lit;

    s.level = line_median(axis, first, p0, p1);
    if (s.level > opt_maxblack) return s;

    while (s.n < nlines) {
        lit = lit_cells(axis, first + s.n * step, step, 1, p0, p1, s.level, &cells);
        /* tolerate a stray cell: hot pixels, compression specks */
        if (lit > 1 + cells / 200) break;
        s.n++;
    }
    if (s.n == nlines) { s.allblack = 1; return s; }

    /*
     * JPEG ringing next to a hard edge speckles the last few bar lines of the
     * 8x8 block that straddles the edge, which stops the scan a little early.
     * Look up to one block further in for a line where the picture really
     * starts; if there is one, the bar extends to there.
     */
    for (int k = 0; k <= CELL && s.n + k < nlines; k++) {
        int win = WINDOW, one;
        if (s.n + k + win > nlines) win = nlines - s.n - k;
        lit = lit_cells(axis, first + (s.n + k) * step, step, win, p0, p1, s.level, &cells);
        one = lit_cells(axis, first + (s.n + k) * step, step, 1, p0, p1, s.level, &cells);
        double cov = cells ? (double)lit / cells : 0.0;
        if (k == 0) s.coverage = cov;
        /* the line itself must be picture, not just its inner neighbours */
        if (cov >= opt_coverage && one >= opt_coverage * cells) {
            s.n += k; s.coverage = cov; break;
        }
    }
    return s;
}

/*
 * Decide how much to crop on the two sides of one axis.
 * Returns 1 if anything is cropped; amounts in *ca, *cb.
 */
static int decide(const char *name, int dim, struct side a, struct side b,
                  int *ca, int *cb)
{
    int tol = dim / 50 > 4 ? dim / 50 : 4;
    int sa = a.n >= 2 && a.coverage >= opt_coverage;
    int sb = b.n >= 2 && b.coverage >= opt_coverage;
    const char *why;

    *ca = *cb = 0;

    if (a.allblack || b.allblack) {
        why = "all black";
    } else if (sa && sb && abs(a.n - b.n) <= tol) {
        *ca = a.n; *cb = b.n;
        why = "two matching strong edges";
    } else if (sa || sb) {
        /* st: the strong side (the thinner one if both are), wk: the other */
        int a_is_st = sa && (!sb || a.n <= b.n);
        struct side st = a_is_st ? a : b, wk = a_is_st ? b : a;
        int cs = 0, cw = 0;
        if (wk.n >= st.n - tol) {
            /* the other side is black at least as far in: bars are symmetric,
               anything darker beyond that is the scene itself */
            cs = st.n;
            cw = wk.n < st.n ? wk.n : st.n;
            why = "one clear frame edge, other side black as deep: symmetric bars";
        } else if (opt_asym) {
            cs = st.n;
            why = "bar on one side only (-a)";
        } else {
            why = "bar on one side only (use -a to accept)";
        }
        if (a_is_st) { *ca = cs; *cb = cw; } else { *cb = cs; *ca = cw; }
    } else {
        why = (a.n || b.n) ? "dark margins but no clear frame edge" : "no dark margins";
    }

    if (opt_verbose)
        fprintf(stderr,
                "  %-10s black %4d/%-4d  coverage %3.0f%%/%-3.0f%%  -> crop %d/%d (%s)\n",
                name, a.n, b.n, a.coverage * 100, b.coverage * 100, *ca, *cb, why);
    return *ca + *cb > 0;
}

/* ---- JPEG I/O ---- */

static jpeg_saved_marker_ptr saved_markers;
static int samp_h[3], samp_v[3];
static struct jpeg_decompress_struct din;   /* kept alive for the markers */

static int read_jpeg(const char *path)
{
    struct my_err jerr;
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }

    din.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = my_error_exit;
    if (setjmp(jerr.jb)) { fclose(f); return -1; }

    jpeg_create_decompress(&din);
    jpeg_stdio_src(&din, f);
    jpeg_save_markers(&din, JPEG_COM, 0xFFFF);
    for (int m = 1; m < 16; m++)             /* APP1..APP15: EXIF, ICC, ... */
        if (m != 14) jpeg_save_markers(&din, JPEG_APP0 + m, 0xFFFF);
    jpeg_read_header(&din, TRUE);

    if (din.jpeg_color_space == JCS_GRAYSCALE) {
        din.out_color_space = JCS_GRAYSCALE;
    } else if (din.jpeg_color_space == JCS_YCbCr || din.jpeg_color_space == JCS_RGB) {
        din.out_color_space = JCS_YCbCr;
    } else {
        fprintf(stderr, "%s: unsupported colour space (CMYK?)\n", path);
        fclose(f);
        return -1;
    }
    for (int i = 0; i < din.num_components && i < 3; i++) {
        samp_h[i] = din.comp_info[i].h_samp_factor;
        samp_v[i] = din.comp_info[i].v_samp_factor;
    }

    jpeg_start_decompress(&din);
    W = din.output_width; H = din.output_height; NC = din.output_components;
    img = malloc((size_t)W * H * NC);
    if (!img) { fprintf(stderr, "out of memory\n"); fclose(f); return -1; }
    while (din.output_scanline < din.output_height) {
        JSAMPROW row = img + (size_t)din.output_scanline * W * NC;
        jpeg_read_scanlines(&din, &row, 1);
    }
    saved_markers = din.marker_list;
    jpeg_finish_decompress(&din);
    fclose(f);
    return 0;
}

static int write_jpeg(const char *path, int x0, int y0, int w, int h)
{
    struct jpeg_compress_struct c;
    struct my_err jerr;
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return -1; }

    c.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = my_error_exit;
    if (setjmp(jerr.jb)) { jpeg_destroy_compress(&c); fclose(f); return -1; }

    jpeg_create_compress(&c);
    jpeg_stdio_dest(&c, f);
    c.image_width = w; c.image_height = h;
    c.input_components = NC;
    c.in_color_space = NC == 1 ? JCS_GRAYSCALE : JCS_YCbCr;
    jpeg_set_defaults(&c);
    jpeg_set_quality(&c, opt_quality, TRUE);
    c.optimize_coding = TRUE;
    for (int i = 0; i < NC && i < 3; i++) {
        c.comp_info[i].h_samp_factor = samp_h[i];
        c.comp_info[i].v_samp_factor = samp_v[i];
    }
    jpeg_start_compress(&c, TRUE);
    for (jpeg_saved_marker_ptr m = saved_markers; m; m = m->next)
        jpeg_write_marker(&c, m->marker, m->data, m->data_length);
    for (int y = 0; y < h; y++) {
        JSAMPROW row = img + ((size_t)(y0 + y) * W + x0) * NC;
        jpeg_write_scanlines(&c, &row, 1);
    }
    jpeg_finish_compress(&c);
    jpeg_destroy_compress(&c);
    if (fclose(f)) { perror(path); return -1; }
    return 0;
}

static int copy_file(const char *from, const char *to)
{
    FILE *in = fopen(from, "rb"), *out;
    char buf[65536];
    size_t n;
    if (!in) { perror(from); return -1; }
    out = fopen(to, "wb");
    if (!out) { perror(to); fclose(in); return -1; }
    while ((n = fread(buf, 1, sizeof buf, in)) > 0)
        if (fwrite(buf, 1, n, out) != n) { perror(to); fclose(in); fclose(out); return -1; }
    fclose(in);
    if (fclose(out)) { perror(to); return -1; }
    return 0;
}

static void usage(void)
{
    fprintf(stderr,
        "usage: smartcrop [options] in.jpg [out.jpg]\n"
        "  -n        dry run: print the crop as WxH+X+Y, write nothing\n"
        "  -v        explain the decision on stderr\n"
        "  -a        also accept one-sided / asymmetric bars\n"
        "  -r W:H    centre-crop the result to this aspect ratio (4:3); -r none to skip\n"
        "  -m FRAC   leave the image alone if the box would keep less than this\n"
        "            fraction of the width or height (0.50)\n"
        "  -c FRAC   boundary coverage needed to call an edge a frame edge (0.50)\n"
        "  -t N      luma difference from bar level that counts as picture (3)\n"
        "  -b N      brightest luma a bar may have (40)\n"
        "  -q N      output JPEG quality (92)\n"
        "exit status: 0 cropped, 1 left unchanged, 2 error\n");
    exit(2);
}

int main(int argc, char **argv)
{
    int o;
    while ((o = getopt(argc, argv, "nvar:c:m:t:b:q:")) != -1) {
        switch (o) {
        case 'n': opt_dryrun = 1; break;
        case 'v': opt_verbose = 1; break;
        case 'a': opt_asym = 1; break;
        case 'r':
            if (!strcmp(optarg, "none")) opt_rw = opt_rh = 0;
            else if (sscanf(optarg, "%d:%d", &opt_rw, &opt_rh) != 2 || opt_rw < 1 || opt_rh < 1) usage();
            break;
        case 'm': opt_minkeep = atof(optarg); break;
        case 'c': opt_coverage = atof(optarg); break;
        case 't': opt_delta = atof(optarg); break;
        case 'b': opt_maxblack = atoi(optarg); break;
        case 'q': opt_quality = atoi(optarg); break;
        default: usage();
        }
    }
    if (argc - optind < 1 || argc - optind > 2) usage();
    if (argc - optind == 1 && !opt_dryrun) usage();
    const char *in = argv[optind], *out = opt_dryrun ? NULL : argv[optind + 1];

    if (read_jpeg(in)) return 2;
    if (opt_verbose) fprintf(stderr, "%s: %dx%d\n", in, W, H);

    int x0 = 0, x1 = W, y0 = 0, y1 = H;
    if (W >= 8 * CELL && H >= 8 * CELL) {
        /* Alternate the axes until stable, so each sees only what the other kept. */
        for (int pass = 0; pass < 3; pass++) {
            int ca, cb, nx0, nx1, ny0, ny1;
            decide("top/bottom", H, scan_side(0, 0, x0, x1), scan_side(0, 1, x0, x1), &ca, &cb);
            ny0 = ca; ny1 = H - cb;
            decide("left/right", W, scan_side(1, 0, ny0, ny1), scan_side(1, 1, ny0, ny1), &ca, &cb);
            nx0 = ca; nx1 = W - cb;
            int same = nx0 == x0 && nx1 == x1 && ny0 == y0 && ny1 == y1;
            x0 = nx0; x1 = nx1; y0 = ny0; y1 = ny1;
            if (same || (pass == 0 && x0 == 0 && x1 == W)) break;
        }
    }

    /*
     * Plausibility: real bars convert between ordinary aspect ratios (4:3,
     * 16:9, scope), which keeps well over half of each dimension.  If the box
     * is smaller than that, it is a thing in the middle, not a film frame:
     * do nothing at all.
     */
    if (x1 - x0 < opt_minkeep * W || y1 - y0 < opt_minkeep * H) {
        if (opt_verbose)
            fprintf(stderr, "  box %dx%d+%d+%d is implausibly small (< %.0f%% of a dimension): not cropping\n",
                    x1 - x0, y1 - y0, x0, y0, opt_minkeep * 100);
        x0 = 0; x1 = W; y0 = 0; y1 = H;
    }

    /*
     * Finally, centre-crop whatever box we ended up with (the detected frame,
     * or the whole image if nothing was removed) to the display aspect ratio.
     */
    if (opt_rw > 0 && opt_rh > 0) {
        long w = x1 - x0, h = y1 - y0;
        if (w * opt_rh > h * opt_rw) {              /* too wide: trim the sides */
            int nw = (int)((h * opt_rw + opt_rh / 2) / opt_rh);
            x0 += (w - nw) / 2; x1 = x0 + nw;
        } else if (w * opt_rh < h * opt_rw) {       /* too tall: trim top and bottom */
            int nh = (int)((w * opt_rh + opt_rw / 2) / opt_rw);
            y0 += (h - nh) / 2; y1 = y0 + nh;
        }
        if (opt_verbose)
            fprintf(stderr, "  centre-cropped to %d:%d\n", opt_rw, opt_rh);
    }

    int cropped = x0 > 0 || y0 > 0 || x1 < W || y1 < H;
    if (opt_dryrun) {
        printf("%dx%d+%d+%d\n", x1 - x0, y1 - y0, x0, y0);
    } else if (cropped) {
        if (write_jpeg(out, x0, y0, x1 - x0, y1 - y0)) return 2;
    } else if (strcmp(in, out) != 0) {
        if (copy_file(in, out)) return 2;
    }
    if (opt_verbose)
        fprintf(stderr, "  result: %dx%d+%d+%d%s\n", x1 - x0, y1 - y0, x0, y0,
                cropped ? "" : " (unchanged)");
    return cropped ? 0 : 1;
}
