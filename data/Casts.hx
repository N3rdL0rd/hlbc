class Box { public var v:Int; public function new(v:Int) { this.v = v; } }
class Main {
    static var log:Array<Int> = [];
    @:keep static function a(x:Int):Int { log.push(x); return x; }
    // safecast-of-null, source typed Dyn
    @:keep static function castNullA(p:Int):Int {
        var e:Array<Dynamic> = cast (p > 100 ? null : null);
        return e == null ? a(1) : a(2);
    }
    // same, but the cast source is statically Array<Box>
    @:keep static function castNullB(p:Int):Int {
        var s:Array<Box> = p > 100 ? null : null;
        var e:Array<Dynamic> = cast s;
        return e == null ? a(1) : a(2);
    }
    // safecast of a NON-null value: Array<Box> vs Array<Dynamic> sources must stay different
    @:keep static function castLiveA(b:Box):Int {
        var s:Array<Box> = [b];
        var e:Array<Dynamic> = cast s;
        return e.length + a(1);
    }
    @:keep static function castLiveB(d:Dynamic):Int {
        var e:Array<Dynamic> = cast d;
        return e.length + a(1);
    }
    // nullcheck order swapped (no effect between the two checks)
    @:keep static function ncA(x:Box, y:Box):Int { return x.v + y.v + a(0); }
    @:keep static function ncB(x:Box, y:Box):Int { return y.v + x.v + a(0); }
    static function main() { Sys.println(1); }
}
