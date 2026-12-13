// fgwires.hlsl - wire meshes (chain-link fences) for DLSS frame generation's depth (crate::fgwires). One source,
// compiled once per pass with PASS defined, and TILE, the side of the square of texels a thread group does.
//
// Depth is the title's own, whichever way round it runs.
//
// passes: 0 thin (texels clearly nearer than something within 3 texels of them, that a 3x3 opening removes), 1 box
// (over a square around each texel: whether the thin texels are dense, or all of the dense ones, which opens the
// mesh's area), 2 mesh (the area widened, and inside it the depth without the wires).
//
// The masks between the passes are packed: bit i of the word at (x, y) is texel (32 x + i, y), and a texel past the
// part of the depth in use is 0. The passes work on a tile and the texels around it in groupshared memory, and read
// each texel past the frame's edge as the edge's (`inside`, `word_at`), as a pass that reads its neighbours from a
// whole texture does.

cbuffer Constants : register(b0)
{
    uint2 rsz;     // the part of the depth in use (render pixels)
    float nearp;   // the plane distances, the lesser and the greater
    float farp;
    uint flags;
    int radius;    // box, mesh: the square's texels each side of its middle (at most BOX_MOST)
    uint mode;     // box: 0 density, 1 least
    float scale;   // box density: 1 where the count times scale is above `above`
    float above;
};

// flags
#define F_DEPTH_INVERTED 1u

int2 inside(int2 q) { return clamp(q, int2(0, 0), int2(rsz) - 1); }

// 1 at the near plane and 0 at the far one.
float rz_of(float d) { return (flags & F_DEPTH_INVERTED) != 0u ? d : 1.0 - d; }
float meters(float rz)
{
    const float far_inf = nearp / max(rz, 1e-9);
    const float finite = nearp * farp / (nearp + max(rz, 0.0) * (farp - nearp));
    return rz <= 0.0 ? 1e5 : ((farp > 1e6 || farp <= nearp) ? far_inf : finite);
}

// The word of a packed mask with texels 32 wx to 32 wx + 31 of row y, each past the frame's edge read as the edge's.
uint word_at(Texture2D<uint> m, int wx, int y)
{
    y = clamp(y, 0, int(rsz.y) - 1);
    const int last = int(rsz.x) - 1;
    const int lw = last >> 5;
    const uint lb = uint(last) & 31u;
    if (wx < 0)
        return (m.Load(int3(0, y, 0)) & 1u) != 0u ? ~0u : 0u;
    const uint w = m.Load(int3(min(wx, lw), y, 0));
    if (wx > lw)
        return ((w >> lb) & 1u) != 0u ? ~0u : 0u;
    if (wx < lw || lb == 31u)
        return w;
    const uint kept = (2u << lb) - 1u;
    return (w & kept) | (((w >> lb) & 1u) != 0u ? ~kept : 0u);
}

// A row of three words, bit 0 of x first: the 32 texels from bit s (below 64).
uint bits_from(uint3 row, uint s)
{
    const uint lo = s < 32u ? row.x : row.y;
    const uint hi = s < 32u ? row.y : row.z;
    const uint o = s & 31u;
    return o == 0u ? lo : (lo >> o) | (hi << (32u - o));
}

// Such a row with each texel's neighbour on the right, or on the left, in its place.
uint3 from_right(uint3 v) { return uint3((v.x >> 1) | (v.y << 31), (v.y >> 1) | (v.z << 31), v.z >> 1); }
uint3 from_left(uint3 v) { return uint3(v.x << 1, (v.y << 1) | (v.x >> 31), (v.z << 1) | (v.y >> 31)); }

// The bits of a word from texel x0 on that are in the frame.
uint in_frame(int x0)
{
    const int n = int(rsz.x) - x0;
    return n >= 32 ? ~0u : (n <= 0 ? 0u : (1u << uint(n)) - 1u);
}

#if TILE != 32
#error the masks' tiles are a word wide
#endif

#if PASS == 0 // ---------------- thin: t0 the title's depth; u0 the thin texels ----------------
// A tile: the depth within 5 texels of it, and whether each texel within 2 of it is near.
Texture2D<float4> depth_in : register(t0);
RWTexture2D<uint> thin_out : register(u0);
#define DS (TILE + 10)
#define NS (TILE + 4)
groupshared float g_rz[DS * DS];
groupshared float g_most[DS * NS];  // along each row of the depth, the nearest within 3 texels of each near column
groupshared float g_least[DS * NS]; // and the farthest
groupshared uint g_near[NS * 3];    // rows of three words, from 32 texels left of the tile
[numthreads(32, 8, 1)] void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const int2 origin = int2(gid.xy) * TILE;
    const int2 d0 = origin - 5, n0 = origin - 2;
    for (uint i = gi; i < DS * DS; i += 256)
        g_rz[i] = rz_of(depth_in.Load(int3(inside(d0 + int2(i % DS, i / DS)), 0)).x);
    for (uint i = gi; i < NS * 3; i += 256)
        g_near[i] = 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint j = gi; j < DS * NS; j += 256)
    {
        const uint at = (j / NS) * DS + j % NS;
        float most = g_rz[at], least = g_rz[at];
        for (uint k = 1; k <= 6; ++k)
        {
            most = max(most, g_rz[at + k]);
            least = min(least, g_rz[at + k]);
        }
        g_most[j] = most;
        g_least[j] = least;
    }
    GroupMemoryBarrierWithGroupSync();
    // Near: about as near as the nearest thing within 3 texels, with something a fifth farther behind.
    for (uint j = gi; j < NS * NS; j += 256)
    {
        const int2 at = int2(j % NS, j / NS);
        const int2 c = inside(n0 + at);
        const int2 s = c - n0 + int2(0, 3);
        const float rz = g_rz[(c.y - d0.y) * DS + c.x - d0.x];
        float nearest = rz, farthest = rz;
        for (int dy = -3; dy <= 3; ++dy)
        {
            nearest = max(nearest, g_most[(s.y + dy) * NS + s.x]);
            farthest = min(farthest, g_least[(s.y + dy) * NS + s.x]);
        }
        const float z = meters(rz);
        if (z < 1.1 * meters(nearest) && meters(farthest) > 1.2 * z)
        {
            const uint x = uint(at.x) + 30u;
            InterlockedOr(g_near[at.y * 3 + (x >> 5)], 1u << (x & 31u));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi >= TILE)
        return;
    // A texel stays after a 3x3 opening if some 3x3 block that holds it is all near: such a texel is part of
    // something at least three texels wide and tall, and is no wire. Rows gi to gi + 4 of the near texels.
    uint3 n[5];
    for (uint k = 0; k < 5; ++k)
        n[k] = uint3(g_near[(gi + k) * 3], g_near[(gi + k) * 3 + 1], g_near[(gi + k) * 3 + 2]);
    uint3 rows[5];
    for (uint k = 0; k < 5; ++k)
        rows[k] = n[k] & from_right(n[k]) & from_left(n[k]);
    uint3 opened = uint3(0u, 0u, 0u);
    for (uint k = 0; k < 3; ++k)
    {
        const uint3 eroded = rows[k] & rows[k + 1] & rows[k + 2];
        opened |= eroded | from_right(eroded) | from_left(eroded);
    }
    const int y = origin.y + int(gi);
    if (y < int(rsz.y))
        thin_out[int2(gid.x, y)] = n[2].y & ~opened.y & in_frame(origin.x);
}
#else
// A tile: t0's rows from `radius` above it to `radius` below it, three words each from 32 texels left of it.
#define BOX_MOST 12
#define ROWS (TILE + 2 * BOX_MOST)
Texture2D<uint> bits_in : register(t0);
groupshared uint g_words[ROWS * 3];
groupshared uint g_row[ROWS * TILE]; // density: each row's count around each of the tile's columns; else its word
groupshared uint g_out[TILE];        // the tile's words
void load_rows(uint3 gid, uint gi)
{
    const int y0 = int(gid.y) * TILE - radius;
    for (uint i = gi; i < (TILE + 2 * radius) * 3; i += 256)
        g_words[i] = word_at(bits_in, int(gid.x) - 1 + int(i % 3), y0 + int(i / 3));
    if (gi < TILE)
        g_out[gi] = 0u;
    GroupMemoryBarrierWithGroupSync();
}
uint3 row_of(uint r) { return uint3(g_words[r * 3], g_words[r * 3 + 1], g_words[r * 3 + 2]); }
// The square's least (whether all are ones) or most (whether any is).
void square(bool least, uint gi)
{
    for (uint r = gi; r < TILE + 2 * radius; r += 256)
    {
        const uint3 row = row_of(r);
        uint w = least ? ~0u : 0u;
        for (int d = -radius; d <= radius; ++d)
        {
            const uint v = bits_from(row, uint(32 + d));
            w = least ? w & v : w | v;
        }
        g_row[r] = w;
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi < TILE)
    {
        uint w = least ? ~0u : 0u;
        for (int d = 0; d <= 2 * radius; ++d)
            w = least ? w & g_row[gi + d] : w | g_row[gi + d];
        g_out[gi] = w;
    }
    GroupMemoryBarrierWithGroupSync();
}
// Whether the square's count times `scale` is above `above`.
void dense(uint gi)
{
    const uint side = 2 * radius + 1;
    const uint window = (1u << side) - 1u;
    for (uint j = gi; j < (TILE + 2 * radius) * TILE; j += 256)
        g_row[j] = countbits(bits_from(row_of(j / TILE), 32u + j % TILE - uint(radius)) & window);
    GroupMemoryBarrierWithGroupSync();
    // Down each column, four rows a thread, by a sum that slides.
    const uint x = gi % TILE, y0 = (gi / TILE) * 4;
    uint n = 0;
    for (uint d = 0; d < side; ++d)
        n += g_row[(y0 + d) * TILE + x];
    for (uint k = 0; k < 4; ++k)
    {
        if (k > 0)
            n = n + g_row[(y0 + k + side - 1) * TILE + x] - g_row[(y0 + k - 1) * TILE + x];
        if (float(n) * scale > above)
            InterlockedOr(g_out[y0 + k], 1u << x);
    }
    GroupMemoryBarrierWithGroupSync();
}
#if PASS == 1 // ---------------- box: t0 a mask; u0 the result ----------------
RWTexture2D<uint> bits_out : register(u0);
[numthreads(32, 8, 1)] void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    load_rows(gid, gi);
    if (mode == 0u)
        dense(gi);
    else
        square(true, gi);
    const int y = int(gid.y) * TILE + int(gi);
    if (gi < TILE && y < int(rsz.y))
        bits_out[int2(gid.x, y)] = g_out[gi] & in_frame(int(gid.x) * TILE);
}
#else // ---------------- mesh: t0 the opened area, t1 the title's depth ----------------
// The area is the opened one widened by the square. u0: the depth frame generation is given: inside the area each
// texel takes the farthest depth within two texels, which takes the wires out and leaves what is behind them whole.
Texture2D<float4> depth_in : register(t1);
RWTexture2D<float4> depth_out : register(u0);
[numthreads(32, 8, 1)] void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    load_rows(gid, gi);
    square(false, gi);
    const int2 origin = int2(gid.xy) * TILE;
    for (uint ty = tid.y; ty < TILE; ty += 8)
    {
        const int2 p = origin + int2(tid.x, ty);
        if (p.x >= int(rsz.x) || p.y >= int(rsz.y))
            break;
        const bool mesh = ((g_out[ty] >> tid.x) & 1u) != 0u;
        const float d = depth_in.Load(int3(p, 0)).x;
        float behind = d;
        if (mesh)
        {
            float rz = rz_of(d);
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx)
                {
                    const float q = depth_in.Load(int3(inside(p + int2(dx, dy)), 0)).x;
                    if (rz_of(q) < rz)
                    {
                        rz = rz_of(q);
                        behind = q;
                    }
                }
        }
        depth_out[p] = float4(behind, 0.0, 0.0, 0.0);
    }
}
#endif
#endif
