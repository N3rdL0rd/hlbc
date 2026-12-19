class Base {
    public function new() {}
    @:keep public function g(x:Bool = false):Int { return x ? 1 : 0; }
}
class Sub extends Base {
    override public function g(x:Bool = false):Int { return x ? 2 : 3; }
}
class VirtualOptionalArgOther {
    static function main() { var b = new Base(); Sys.println(f(b)); }
    @:keep static function f(b:Base):Int { return b.g(true); }
}
