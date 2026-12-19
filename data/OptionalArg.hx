class Main {
    static function g(x:Bool = false, y:Int = 7):Bool { return x && y == 7; }
    static function main() { Sys.println(f(1)); }
    @:keep static function f(p:Int):Bool { return g(false, 7); }
}
