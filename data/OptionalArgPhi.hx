class Main {
    @:keep static var sink:Int = 0;
    @:keep static function g(x:Bool = false, y:Int = 7):Bool { return x && y == 7; }
    static function main() { Sys.println(f(1)); }
    @:keep static function f(p:Int):Bool {
        var q:Int;
        if (p > 0) { q = 7; sink = 1; } else { q = 7; sink = 2; }
        var t:Bool = g(false, q);
        return t && q == 7;
    }
}
