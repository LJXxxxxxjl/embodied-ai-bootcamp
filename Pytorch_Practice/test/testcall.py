class Person:
    def __call__(self, name):
        print("__call__"+"hello "+ name)
    def Hello(self, name):
        print("hello"+ name)
person=Person()
person("gaon")
person.Hello("xixi")
