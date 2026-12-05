const std = @import("std");
const ze = @import("ze");
const TpComm = @import("tp").TpComm;

const repeats = 80;
const max_bytes = 128 * 2048 * @sizeOf(f32);

fn now() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * 1_000_000_000 + @as(u64, @intCast(t.nsec));
}

fn run(gpus: []ze.Gpu, paired: bool, ranks: []const usize) !void {
    var comm = try TpComm.initPartitions(gpus, @embedFile("tp.bin"), max_bytes, paired);
    var dst: [4]*anyopaque = undefined;
    var lists: [4]ze.H = undefined;
    const values: [*]f32 = @ptrCast(@alignCast(try gpus[0].hostAlloc(max_bytes)));
    @memset(values[0 .. max_bytes / @sizeOf(f32)], 1);
    for (gpus, 0..) |*gpu, rank| {
        lists[rank] = try gpu.immediate(0, 0);
        dst[rank] = try gpu.deviceAlloc(max_bytes);
        for (comm.send_buf[rank]) |p| {
            try ze.check(gpu.api.zeCommandListAppendMemoryCopy(lists[rank], p, values, max_bytes, null, 0, null));
            if (paired) {
                const second: *anyopaque = @ptrFromInt(@intFromPtr(p) + comm.max_bytes);
                try ze.check(gpu.api.zeCommandListAppendMemoryCopy(lists[rank], second, values, max_bytes, null, 0, null));
            }
        }
    }
    const queues = lists[0..gpus.len];
    const output = dst[0..gpus.len];
    try comm.syncAll(gpus, queues);
    for ([_]usize{ 1, 2, 4, 8, 16, 24, 32, 64, 128 }) |rows| {
        var samples: [7]f64 = undefined;
        for (0..2) |_| try comm.allReduceF32(gpus, queues, null, output, rows * 2048);
        try comm.syncAll(gpus, queues);
        for (&samples) |*sample| {
            const t = now();
            for (0..repeats) |_| try comm.allReduceF32(gpus, queues, null, output, rows * 2048);
            try comm.syncAll(gpus, queues);
            sample.* = @as(f64, @floatFromInt(now() - t)) / repeats / 1000;
        }
        @memset(values[0 .. rows * 2048], 0);
        try ze.check(gpus[0].api.zeCommandListAppendMemoryCopy(queues[0], values, output[0], rows * 2048 * 4, null, 0, null));
        try comm.syncAll(gpus, queues);
        const expect: f32 = if (paired) 4 else @floatFromInt(gpus.len);
        for (values[0 .. rows * 2048]) |v| if (v != expect) return error.InvalidReduction;
        @memset(values[0 .. rows * 2048], 1);
        std.mem.sort(f64, &samples, {}, std.sort.asc(f64));
        std.debug.print("tp={d} ranks={any} paired={} rows={d} payload_B={d} median_us={d:.2} min_us={d:.2} max_us={d:.2}\n", .{
            gpus.len, ranks, paired, rows, rows * 2048 * 4, samples[3], samples[0], samples[6],
        });
    }
}

pub fn main() !void {
    var g: [4]ze.Gpu = undefined;
    try ze.Gpu.openPeers(0xe223, &g);
    defer ze.Gpu.closePeers(&g);
    try run(&g, false, &.{ 0, 1, 2, 3 });
    for (0..4) |a| for (a + 1..4) |b| {
        var pair = [_]ze.Gpu{ g[a], g[b] };
        try run(&pair, false, &.{ a, b });
        g[a] = pair[0];
        g[b] = pair[1];
    };
    try run(g[0..2], true, &.{ 0, 1 });
}
